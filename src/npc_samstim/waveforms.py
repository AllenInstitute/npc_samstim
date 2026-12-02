from __future__ import annotations

import ast
import concurrent.futures
import dataclasses
import datetime
import enum
import functools
import logging
from collections.abc import Callable, Iterable
from typing import Any, Literal, Protocol

import DynamicRoutingTask.TaskUtils
import npc_ephys
import npc_io
import npc_stim
import npc_sync
import numba
import numpy as np
import numpy.typing as npt
import scipy.signal
import tqdm
import zarr

from npc_samstim import sound_alignment

logger = logging.getLogger(__name__)


class WaveformModality(enum.Enum):
    SOUND = enum.auto()
    OPTO = enum.auto()

    def __str__(self) -> str:
        return self.name.lower()

    @classmethod
    def from_factory(cls, s: Any) -> WaveformModality:
        if isinstance(s, WaveformModality):
            return s
        s = str(s)
        if any(
            label in s.lower()
            for label in ("sound", "audio", "tone", "noise", "acoustic")
        ):
            return cls.SOUND
        if any(label in s.lower() for label in ("opto", "optic")):
            return cls.OPTO
        raise ValueError(f"Could not determine modality from {s!r}")


class Waveform(Protocol):
    @property
    def name(self) -> str:
        raise NotImplementedError

    @property
    def modality(self) -> WaveformModality:
        raise NotImplementedError

    @property
    def samples(self) -> npt.NDArray[np.float64]:
        raise NotImplementedError

    @property
    def sampling_rate(self) -> float:
        raise NotImplementedError

    @property
    def duration(self) -> float:
        return float(len(self.samples) / self.sampling_rate)

    @property
    def timestamps(self) -> npt.NDArray[np.float64]:
        return np.linspace(0.0, self.duration, len(self.samples), endpoint=False)

    def __eq__(self, other) -> bool:
        try:
            return (
                np.array_equal(self.samples, other.samples)
                and self.sampling_rate == other.sampling_rate
            )
        except (AttributeError, TypeError):
            return NotImplemented

    def __hash__(self) -> int:
        return hash((self.samples.tobytes(), self.sampling_rate))


class SimpleWaveform(Waveform):
    """
    >>> waveform = SimpleWaveform(name='test', modality='opto',sampling_rate=1, samples=np.array([1, 2, 3]))
    >>> waveform.duration
    3.0
    >>> waveform.timestamps
    array([0., 1., 2.])
    """

    def __init__(
        self,
        name: str,
        modality: str | WaveformModality,
        sampling_rate: float,
        samples: npt.NDArray[np.float64],
    ) -> None:
        self._samples = samples
        self._sampling_rate = sampling_rate
        self._name = name.replace(" ", "_")
        self._modality = WaveformModality.from_factory(modality)

    @property
    def name(self) -> str:
        return self._name

    @property
    def modality(self) -> WaveformModality:
        return self._modality

    @property
    def samples(self) -> npt.NDArray[np.float64]:
        return self._samples

    @property
    def sampling_rate(self) -> float:
        return self._sampling_rate


class LazyWaveform(Waveform):
    """Pass a function with args and kwargs used to generate the waveform
    on-demand, to avoid carrying around many not-so-small arrays in memory.

    If the function is wrapped with functools.cache or similar, then we
    waveforms available immediately and stored only once for each unique
    parameter set.

    >>> waveform = LazyWaveform(name='test', modality='opto', sampling_rate=1, fn=lambda dtype: np.array([1, 2, 3], dtype=dtype), dtype=np.float64)
    >>> waveform.samples
    array([1., 2., 3.])
    >>> waveform.duration
    3.0
    >>> waveform.timestamps
    array([0., 1., 2.])
    """

    def __init__(
        self,
        name: str,
        modality: str | WaveformModality,
        sampling_rate: float,
        fn: Callable[..., npt.NDArray[np.float64]],
        **kwargs,
    ) -> None:
        self._name = name.replace(" ", "_")
        self._modality = WaveformModality.from_factory(modality)
        self._sampling_rate = sampling_rate
        self._fn = fn
        self._kwargs = kwargs
        for k, v in kwargs.items():
            if isinstance(v, np.ndarray):
                # convert to tuple to make hashable (for caching)
                self._kwargs[k] = tuple(v)

    @property
    def name(self) -> str:
        return self._name

    @property
    def modality(self) -> WaveformModality:
        return self._modality

    @property
    def sampling_rate(self) -> float:
        return self._sampling_rate

    @property
    def samples(self) -> npt.NDArray[np.float64]:
        return self._fn(**self._kwargs)


def _get_waveform_active_interval(waveform: Waveform) -> tuple[float, float]:
    """Start and stop within a command buffer, matching TaskControl's opto marker.

    TaskControl raises the opto marker wherever the analog command is positive.
    Each sample is held for one sampling interval, so the stop is the boundary
    after the final positive sample.
    """
    active_samples = np.flatnonzero(waveform.samples > 0)
    if not active_samples.size:
        logger.warning(
            "No positive samples found in %s waveform; using the full buffer",
            waveform.name,
        )
        return 0.0, waveform.duration
    return (
        float(active_samples[0] / waveform.sampling_rate),
        float((active_samples[-1] + 1) / waveform.sampling_rate),
    )


@dataclasses.dataclass(frozen=True, eq=True)
class StimPresentation:
    """
    Info about a waveform-stimulus when it was triggered: its sample values (ideal, not actual), the time it was
    sent, the expected duration, etc.

    >>> presentation = StimPresentation(
    ...     trial_idx=0,
    ...     waveform=SimpleWaveform(name="test", modality="sound", sampling_rate=1, samples=np.array([1, 2, 3])),
    ...     trigger_time_on_sync=0,
    ...     )
    >>> presentation.duration
    3.0
    """

    trial_idx: int
    waveform: Waveform
    trigger_time_on_sync: float

    @property
    def duration(self) -> float:
        return self.waveform.duration


class StimRecording(Protocol):
    """Timing information about a waveform-stimulus as recorded."""

    @property
    def name(self) -> str:
        """Descriptive name - will be used as key in `nwb.stimuli` dict"""
        raise NotImplementedError

    @property
    def modality(self) -> WaveformModality:
        raise NotImplementedError

    @property
    def onset_time_on_sync(self) -> float:
        raise NotImplementedError

    @property
    def offset_time_on_sync(self) -> float:
        raise NotImplementedError

    @property
    def latency(self) -> float | None:
        raise NotImplementedError


class FlexStimRecording(StimRecording):
    """Information about an actual recording of a waveform-stimulus, mainly for
    obtaining onset and offset of the stimulus.

    >>> presentation = StimPresentation(
    ...     trial_idx=0,
    ...     waveform=SimpleWaveform(
    ...         name="test",
    ...         modality="sound",
    ...         sampling_rate=1,
    ...         samples=np.array([1, 2, 3]),
    ...     ),
    ...     trigger_time_on_sync=0,
    ... )
    >>> recording = FlexStimRecording(presentation=presentation, latency=0.1)
    >>> recording.onset_time_on_sync
    0.1
    >>> recording.offset_time_on_sync
    3.1

    >>> recorded_waveform = SimpleWaveform(
    ...     name="test",
    ...     modality="sound",
    ...     sampling_rate=1,
    ...     samples=np.array([1, 2, 3]),
    ... )
    >>> recording = FlexStimRecording(waveform=recorded_waveform, onset_time_on_sync=0.1)
    >>> recording.offset_time_on_sync
    3.1
    """

    def __init__(
        self,
        name: str | None = None,
        modality: str | WaveformModality | None = None,
        presentation: StimPresentation | None = None,
        waveform: Waveform | None = None,
        trigger_time_on_sync: float | None = None,
        latency: float | None = None,
        onset_time_on_sync: float | None = None,
        offset_time_on_sync: float | None = None,
    ) -> None:
        if not (name or presentation or waveform):
            raise ValueError(
                "At least one of `name`, `presentation`, `waveform` must be provided"
            )
        if not (presentation or waveform):
            raise ValueError(
                "At least one of `presentation`, `waveform` must be provided"
            )
        if not (presentation or waveform):
            raise ValueError(
                "At least one of `presentation` or `waveform` must be provided"
            )
        if latency is None and onset_time_on_sync is None:
            raise ValueError(
                "At least one of `latency` or `onset_time_on_sync` must be provided"
            )
        if not (presentation or waveform) and offset_time_on_sync is None:
            raise ValueError(
                "At least one of `presentation`, `waveform`, `offset_time_on_sync` must be provided"
            )
        # minimum attrs:
        self.presentation = presentation
        self.waveform = waveform
        self.trigger_time_on_sync = trigger_time_on_sync
        self._name = None if name is None else name.replace(" ", "_")
        self._modality = (
            None if modality is None else WaveformModality.from_factory(modality)
        )

        # attrs that can potentially be derived from other attrs:
        self._latency = latency
        self._onset_time_on_sync = onset_time_on_sync
        self._offset_time_on_sync = offset_time_on_sync

    @property
    def name(self) -> str:
        if self._name is not None:
            return self._name
        if self.waveform is not None:
            return self.waveform.name
        assert self.presentation is not None
        return self.presentation.waveform.name

    @property
    def modality(self) -> WaveformModality:
        if self._modality is not None:
            return self._modality
        if self.waveform is not None:
            return self.waveform.modality
        assert self.presentation is not None
        return self.presentation.waveform.modality

    @property
    def latency(self) -> float | None:
        if self._latency is not None:
            return self._latency
        assert self._onset_time_on_sync is not None
        if self.presentation is not None:
            return self.onset_time_on_sync - self.presentation.trigger_time_on_sync
        if self.trigger_time_on_sync is not None:
            return self.onset_time_on_sync - self.trigger_time_on_sync
        logger.warning("No trigger time available - cannot calculate latency")
        return None

    @property
    def onset_time_on_sync(self) -> float:
        if self._onset_time_on_sync is not None:
            return self._onset_time_on_sync
        assert self.latency is not None
        if self.presentation is not None:
            return float(
                np.nansum([self.presentation.trigger_time_on_sync, self.latency])
            )
        assert self.trigger_time_on_sync is not None
        return float(np.nansum([self.trigger_time_on_sync, self.latency]))

    @property
    def offset_time_on_sync(self) -> float:
        if self._offset_time_on_sync is not None:
            return self._offset_time_on_sync
        if self.waveform is not None:
            return self.onset_time_on_sync + self.duration
        assert self.presentation is not None
        return self.onset_time_on_sync + self.presentation.duration

    @property
    def duration(self) -> float:
        if self.waveform is not None:
            return self.waveform.duration
        return self.offset_time_on_sync - self.onset_time_on_sync


class NullRecording(FlexStimRecording):
    """A recording which didn't yield any useful information"""

    pass


def get_waveforms_from_stim_file(
    stim_file_or_dataset: npc_stim.StimPathOrDataset,
    waveform_type: Literal["sound", "audio", "opto"],
) -> tuple[Waveform | None, ...]:
    if any(s in waveform_type for s in ("sound", "audio")):
        return get_audio_waveforms_from_stim_file(stim_file_or_dataset)
    if "opto" in waveform_type:
        return get_opto_waveforms_from_stim_file(stim_file_or_dataset)
    raise ValueError(
        f"Unexpected value: {waveform_type = }. Should be 'sound' or 'opto'."
    )


def get_audio_waveforms_from_stim_file(
    stim_file_or_dataset: npc_stim.StimPathOrDataset,
) -> tuple[Waveform | None, ...]:
    """
    >>> path = 's3://aind-ephys-data/ecephys_662892_2023-08-21_12-43-45/behavior/RFMapping_662892_20230821_124434.hdf5'
    >>> waveforms = get_audio_waveforms_from_stim_file(path)
    >>> next(w for w in waveforms if w is not None).duration
    0.25
    """
    stim_data = npc_stim.get_h5_stim_data(stim_file_or_dataset)

    trialSoundArray: list[npt.NDArray] | None = stim_data.get("trialSoundArray", None)
    if (
        trialSoundArray is None
        or len(trialSoundArray) == 0
        or all(a.size == 0 for a in trialSoundArray)
    ):
        print("trialSoundArray empty; regenerating sound arrays")
        return generate_sound_waveforms(stim_data)

    # extract saved waveforms
    waveforms: list[Waveform | None] = [None] * npc_stim.get_num_trials(stim_data)
    for idx in range(len(waveforms)):
        if any(trialSoundArray[idx]):
            if sound_type := stim_data.get("trialSoundType"):
                name = sound_type[idx].decode()
            elif (noise := stim_data.get("trialAMNoiseFreq")) and ~np.isnan(noise[idx]):
                name = "AM_noise"
            elif (noise := stim_data.get("trialNoiseFreq")) and ~np.isnan(
                noise[idx]
            ).any():
                # older sessions use `trialNoiseFreq`, which contains two values
                name = "bandpass_filtered_noise"
            elif (
                tone := stim_data.get("trialToneFreq")
                or stim_data.get("trialSoundFreq")
            ) and ~np.isnan(tone[idx]):
                name = "tone"
            elif (sound_type := stim_data.get("soundType")) is not None:
                name = sound_type[()].decode()
            else:
                raise ValueError(
                    f"Could not determine sound type for trial {idx} in {stim_file_or_dataset}"
                )
            waveforms[idx] = SimpleWaveform(
                name=name,
                modality=WaveformModality.SOUND,
                sampling_rate=stim_data["soundSampleRate"][()],
                samples=trialSoundArray[idx],
            )
    return tuple(waveforms)


def get_opto_waveforms_from_stim_file(
    stim_file_or_dataset: npc_stim.StimPathOrDataset,
) -> tuple[Waveform | None, ...]:
    stim_data = npc_stim.get_h5_stim_data(stim_file_or_dataset)
    if "trialOptoDur" not in stim_data or len(stim_data["trialOptoDur"]) == 0:
        raise ValueError(
            f"trialOptoDur is empty - no opto waveforms to generate from {stim_file_or_dataset}"
        )
    return generate_opto_waveforms(stim_data)


@functools.wraps(DynamicRoutingTask.TaskUtils.makeSoundArray)
@functools.cache
def get_cached_sound_waveform(*args, **kwargs) -> npt.NDArray[np.float64]:
    # any unhashable args/kwargs (incl np.ndarray) will raise TypeError
    return DynamicRoutingTask.TaskUtils.makeSoundArray(*args, **kwargs)


@functools.wraps(DynamicRoutingTask.TaskUtils.getOptoPulseWaveform)
@functools.cache
def get_cached_opto_pulse_waveform(*args, **kwargs) -> npt.NDArray[np.float64]:
    # any unhashable args/kwargs (incl np.ndarray) will raise TypeError
    return DynamicRoutingTask.TaskUtils.getOptoPulseWaveform(*args, **kwargs)


def generate_sound_waveforms(
    stim_file_or_dataset: npc_stim.StimPathOrDataset,
) -> tuple[Waveform | None, ...]:
    """
    >>> path = 's3://aind-ephys-data/ecephys_668755_2023-08-31_12-33-31/behavior/DynamicRouting1_668755_20230831_131418.hdf5'
    >>> waveforms = generate_sound_waveforms(path)
    >>> next(w for w in waveforms if w is not None).duration
    0.5
    """
    stim_data = npc_stim.get_h5_stim_data(stim_file_or_dataset)

    nTrials = npc_stim.get_num_trials(stim_data)
    trialSoundDur = stim_data["trialSoundDur"][:nTrials]
    trialSoundFreq = stim_data["trialSoundFreq"][:nTrials]
    if "trialSoundSeed" in stim_data:
        trialSoundSeed = stim_data["trialSoundSeed"][:nTrials]
    else:
        logger.debug(
            "trialSoundSeed not found; likely older (2022) recording; setting to None"
        )
        trialSoundSeed = [None] * nTrials
    trialSoundType = stim_data["trialSoundType"][:nTrials]
    trialSoundVolume = stim_data["trialSoundVolume"][:nTrials]
    trialSoundAM = stim_data["trialSoundAM"][:nTrials]
    soundSampleRate = stim_data["soundSampleRate"][()]
    soundHanningDur = stim_data["soundHanningDur"][()]

    waveforms: list[Waveform | None] = [None] * nTrials
    for idx in range(len(waveforms)):
        if trialSoundType[idx].decode() == "":
            continue
        if trialSoundType[idx].decode() == "tone":
            # accounts for a quirk of how the trial sound frequencies are saved
            freq = trialSoundFreq[idx][0]
        else:
            freq = trialSoundFreq[idx]

        waveforms[idx] = LazyWaveform(
            name=trialSoundType[idx].decode(),
            modality=WaveformModality.SOUND,
            sampling_rate=soundSampleRate,
            fn=get_cached_sound_waveform,
            soundType=trialSoundType[idx].decode(),
            sampleRate=soundSampleRate,
            dur=trialSoundDur[idx],
            hanningDur=soundHanningDur,
            vol=trialSoundVolume[idx],
            freq=freq,
            AM=trialSoundAM[idx],
            seed=trialSoundSeed[idx],
        )

    return tuple(waveforms)


def _parse_opto_devices(devices: Any) -> tuple[str, ...]:
    """Normalize a TaskControl opto device entry (eg b"['laser_488']", 'laser_488', or a
    sequence) to a tuple of device names."""
    if isinstance(devices, bytes):
        devices = devices.decode()
    if isinstance(devices, str):
        try:
            devices = ast.literal_eval(devices)
        except (SyntaxError, ValueError):
            devices = (devices,)
    if isinstance(devices, str) or not isinstance(devices, Iterable):
        devices = (devices,)
    return tuple(d.decode() if isinstance(d, bytes) else str(d) for d in devices)


def _trial_opto_voltage_from_power(
    stim_data: Any, nTrials: int, device_index: int | None = None
) -> npt.NDArray[np.float64]:
    """Per-trial opto voltage for stim files that store `trialOptoPower` (mW) instead of
    `trialOptoVoltage` (OptoTagging.py from samgale/DynamicRoutingTask@55e88fa).

    The task builds each waveform with `amp=optoVoltage[device][str(power)]`, so the voltage
    is looked up from the saved `optoVoltage` table rather than recomputed from calibration.
    Trials with NaN power get NaN voltage (and are skipped).
    """
    if "trialOptoPower" not in stim_data or "optoVoltage" not in stim_data:
        raise KeyError(
            "Stim file has neither `trialOptoVoltage` nor `trialOptoPower` + `optoVoltage`"
        )
    power = np.asarray(stim_data["trialOptoPower"][:nTrials], dtype=float)
    if power.ndim > 1:
        power = power[:, device_index or 0]
    voltage_table = stim_data["optoVoltage"]
    trial_devices = stim_data.get("trialOptoDevice")
    names = tuple(voltage_table.keys())
    if trial_devices is None and len(names) != 1:
        raise ValueError(
            f"Multiple opto devices in `optoVoltage` ({names}) without `trialOptoDevice`"
        )
    voltage = np.full(nTrials, np.nan)
    for trialnum in range(nTrials):
        pwr = power[trialnum]
        if np.isnan(pwr):
            continue
        if trial_devices is None:
            device_name = names[0]
        else:
            device_name = _parse_opto_devices(trial_devices[trialnum])[
                device_index or 0
            ]
        table = voltage_table[device_name]
        matches = [k for k in table.keys() if np.isclose(float(k), pwr)]
        if len(matches) != 1:
            raise ValueError(
                f"Trial {trialnum}: no unique `optoVoltage[{device_name!r}]` entry for "
                f"power {pwr} mW (available: {list(table.keys())})"
            )
        voltage[trialnum] = float(np.asarray(table[matches[0]][()]).flat[0])
    return voltage


def generate_opto_waveforms(
    stim_file_or_dataset: npc_stim.StimPathOrDataset, device_index: int | None = None
) -> tuple[Waveform | None, ...]:
    """
    >>> path = 's3://aind-ephys-data/ecephys_662892_2023-08-21_12-43-45/behavior/OptoTagging_662892_20230821_125915.hdf5'
    >>> waveforms = generate_opto_waveforms(path)
    >>> next(w for w in waveforms if w is not None).duration
    0.2025
    """
    stim_data = npc_stim.get_h5_stim_data(stim_file_or_dataset)

    nTrials = npc_stim.get_num_trials(stim_data)

    trialOptoDur = stim_data["trialOptoDur"][:nTrials].squeeze()
    if "trialOptoVoltage" in stim_data:
        trialOptoVoltage = stim_data["trialOptoVoltage"][:nTrials].squeeze()
    else:
        trialOptoVoltage = _trial_opto_voltage_from_power(
            stim_data, nTrials, device_index
        )

    # TODO update `trialOptoDelay` to accommodate multiple devices (task only)
    # Sam says: there is a trialOptoDelay value for each device (because the
    # analog output has to start synchronously for each laser but you might
    # want one laser to actually turn on later than the other one)
    if "trialOptoDelay" in stim_data:
        trialOptoDelay = stim_data["trialOptoDelay"][:nTrials]
    elif "optoDelay" in stim_data:
        trialOptoDelay = np.ones(nTrials) * stim_data["optoDelay"][()]
    else:
        trialOptoDelay = np.zeros(nTrials)

    if "trialOptoOffRamp" in stim_data:
        trialOptoOffRamp = stim_data["trialOptoOffRamp"][:nTrials]
    elif "optoOffRamp" in stim_data:
        trialOptoOffRamp = np.ones(nTrials) * stim_data["optoOffRamp"]
    else:
        trialOptoOffRamp = np.zeros(nTrials)

    if "trialOptoOnRamp" in stim_data:
        trialOptoOnRamp = stim_data["trialOptoOnRamp"][:nTrials]
    elif "optoOnRamp" in stim_data:
        trialOptoOnRamp = np.ones(nTrials) * stim_data["optoOnRamp"]
    else:
        trialOptoOnRamp = np.zeros(nTrials)

    if "trialOptoSinFreq" in stim_data:
        trialOptoSinFreq = stim_data["trialOptoSinFreq"][:nTrials]
    elif "optoSinFreq" in stim_data:
        trialOptoSinFreq = np.ones(nTrials) * stim_data["optoSinFreq"]
    else:
        trialOptoSinFreq = np.zeros(nTrials)

    if "optoSampleRate" in stim_data.keys():
        optoSampleRate = stim_data["optoSampleRate"][()]
    else:
        optoSampleRate = 2000

    if "trialOptoOnsetFrame" in stim_data.keys():
        trialOptoOnsetFrame = stim_data["trialOptoOnsetFrame"][:nTrials]
    else:
        trialOptoOnsetFrame = np.ones(nTrials) * stim_data["trialOptoOnsetFrame"]

    def device(array: npt.NDArray) -> npt.NDArray:
        if array.ndim > 1:
            return array[:, device_index or 0]
        return array

    def opto_offset_voltage(trialnum: int) -> float:
        offset_data = stim_data.get("optoOffsetVoltage")
        if offset_data is None:
            return 0.0

        def scalar(value: Any) -> float:
            try:
                value = value[()]
            except (IndexError, KeyError, TypeError):
                pass
            return float(np.asarray(value).flat[0])

        if not hasattr(offset_data, "keys"):
            return scalar(offset_data)

        device_names = tuple(offset_data.keys())
        if len(device_names) == 1:
            return scalar(offset_data[device_names[0]])

        trial_devices = stim_data.get("trialOptoDevice")
        if trial_devices is not None:
            devices: Any = trial_devices[trialnum]
        else:
            global_device = stim_data.get("optoDev")
            if global_device is None:
                global_device = stim_data.get("optoDevName")
            if global_device is None:
                raise ValueError(
                    "Multiple opto offset voltages found without opto device metadata"
                )
            devices = global_device[()]

        selected_device = _parse_opto_devices(devices)[device_index or 0]
        if selected_device not in device_names:
            raise ValueError(
                f"Opto offset voltage not found for device {selected_device!r}"
            )
        return scalar(offset_data[selected_device])

    waveforms: list[Waveform | None] = [None] * nTrials
    for trialnum in range(0, nTrials):
        if any(
            np.isnan(v[trialnum]) or v[trialnum] == 0
            for v in (trialOptoDur, trialOptoVoltage)
        ) or np.isnan(trialOptoOnsetFrame[trialnum]):
            continue

        if trialOptoSinFreq[trialnum] != 0:
            name = "sine"
        else:
            name = "square"

        waveform = LazyWaveform(
            name=name,
            modality=WaveformModality.OPTO,
            sampling_rate=optoSampleRate,
            fn=get_cached_opto_pulse_waveform,
            sampleRate=optoSampleRate,
            amp=device(trialOptoVoltage)[trialnum],
            dur=device(trialOptoDur)[trialnum],
            delay=device(trialOptoDelay)[trialnum],
            freq=device(trialOptoSinFreq)[trialnum],
            onRamp=device(trialOptoOnRamp)[trialnum],
            offRamp=device(trialOptoOffRamp)[trialnum],
            offset=opto_offset_voltage(trialnum),
        )
        assert waveform is not None and waveform.samples.any()
        waveforms[trialnum] = waveform

    return tuple(waveforms)


def find_envelope(s, t, dmin=1, dmax=1):
    # locals min
    lmin = (np.diff(np.sign(np.diff(s))) > 0).nonzero()[0] + 1
    # locals max
    lmax = (np.diff(np.sign(np.diff(s))) < 0).nonzero()[0] + 1

    # global min of dmin-chunks of locals min
    lmin = lmin[
        [i + np.argmin(s[lmin[i : i + dmin]]) for i in range(0, len(lmin), dmin)]
    ]
    # global max of dmax-chunks of locals max
    lmax = lmax[
        [i + np.argmax(s[lmax[i : i + dmax]]) for i in range(0, len(lmax), dmax)]
    ]

    # upsample envelope to original sampling rate
    s_min = np.interp(t, t[lmin], s[lmin])
    s_max = np.interp(t, t[lmax], s[lmax])

    return s_min, s_max


@numba.njit(parallel=True)
def _xcorr(v, w, t) -> tuple[float, float]:
    c = np.correlate(v, w)
    return t[np.argmax(c)], np.max(c)


NIDAQ_SOUND_ONSET_CORRECTION_SEC: float = -19.7e-6
"""Constant added to sound onsets found in the PXI NI-DAQ speaker recording.

Calibrated against the sync-line "sound running" marker (which marks the first
sample of the analog-output buffer) in 33 sessions recorded 2023-08-31 to
2023-12-14 (rig NP3, PXI-6133): with the barcode-smoothed clock
(`get_nidaq_clock`), the median onset error of AM-noise trials was +19.7 us,
with per-session medians 14.5-25.5 us. Most likely the relative timing of OpenEphys
NI-DAQ TTL event stamps (used for barcodes) and analog samples (about half a
30 kHz sample), plus a few us of analog delay. See `experiments/aud_xcorr`."""


def xcorr(
    nidaq_data: npt.NDArray[np.int16],
    nidaq_timing: npc_ephys.EphysTimingInfo,
    nidaq_channel: int,
    presentations: Iterable[StimPresentation | None],
    use_envelope: bool = False,
    padding_sec: float = 0.15,
    legacy: bool = False,
    **kwargs,
) -> tuple[StimRecording | None, ...]:
    """Find stimulus onsets in an analog NI-DAQ recording of the stimulus signal.

    - sound: model-based two-stage alignment (`align_sound`), unless `legacy=True`
    - opto: raw cross-correlation of the command waveform (`xcorr_legacy`)

    Extra kwargs are passed to `align_sound` (sound) or `xcorr_legacy` (opto).
    """
    presentations = tuple(presentations)
    modality = next(p for p in presentations if p is not None).waveform.modality
    if modality is WaveformModality.SOUND and not legacy:
        if use_envelope:
            logger.debug("`use_envelope` only applies to `xcorr_legacy`: ignored")
        return align_sound(
            nidaq_data=nidaq_data,
            nidaq_timing=nidaq_timing,
            nidaq_channel=nidaq_channel,
            presentations=presentations,
            **kwargs,
        )
    kwargs.pop("clock", None)
    return xcorr_legacy(
        nidaq_data,
        nidaq_timing,
        nidaq_channel,
        presentations,
        use_envelope=use_envelope,
        padding_sec=padding_sec,
        **kwargs,
    )


def _clock_from_timing(
    nidaq_timing: npc_ephys.EphysTimingInfo,
) -> sound_alignment.SampleClock:
    """`npc_ephys` timing (affine + dropped samples, if available) as a SampleClock."""
    drops = tuple(getattr(nidaq_timing, "drops", ()) or ())
    return sound_alignment.SampleClock(
        slope=1 / nidaq_timing.sampling_rate,
        intercept=nidaq_timing.start_time,
        drop_positions=np.array([p for p, _ in drops], dtype=np.float64),
        drop_sizes=np.array([n for _, n in drops], dtype=np.float64),
    )


def get_nidaq_clock(
    sync: npc_sync.SyncPathOrDataset,
    nidaq_device: npc_ephys.EphysTimingInfoOnPXI,
    nidaq_timing: npc_ephys.EphysTimingInfoOnSync,
    smoothing_window: int = 9,
) -> sound_alignment.SampleClock:
    """NI-DAQ sample index -> sync time: `npc_ephys`' timing model (affine fit to all
    barcodes, plus dropped samples) with a smooth correction for clock wander from
    the moving-average barcode residuals (see `sound_alignment.SampleClock`)."""
    sync = npc_sync.get_sync_data(sync)
    sync_times, sync_ids = npc_ephys.barcodes.extract_barcodes_from_times(
        on_times=sync.get_rising_edges("barcode_ephys", units="seconds"),
        off_times=sync.get_falling_edges("barcode_ephys", units="seconds"),
        total_time_on_line=sync.total_seconds,
    )
    device = nidaq_device.device
    nominal_rate = float(nidaq_device.sampling_rate)
    channel = getattr(npc_ephys.openephys, "BARCODE_TTL_CHANNEL", 1)
    dev_times, dev_ids = npc_ephys.barcodes.extract_barcodes_from_times(
        on_times=device.ttl_sample_numbers[device.ttl_states == channel] / nominal_rate,
        off_times=device.ttl_sample_numbers[device.ttl_states == -channel]
        / nominal_rate,
        total_time_on_line=device.ttl_sample_numbers[-1] / nominal_rate,
    )
    s, k = npc_ephys.sample_drops.pair_barcodes(
        sync_times, sync_ids, np.asarray(dev_times) * nominal_rate, dev_ids
    )
    base = _clock_from_timing(nidaq_timing)
    keep = npc_ephys.sample_drops.reject_mispairs(s, base.sample_to_time(k))
    if keep.sum() < 2:
        raise ValueError(
            f"Fewer than two matched barcodes between sync and {device.name}"
        )
    return sound_alignment.SampleClock.from_barcodes(
        sample_numbers=k[keep],
        sync_times=s[keep],
        smoothing_window=smoothing_window,
        base=base,
    )


def align_sound(
    nidaq_data: npt.NDArray[np.int16],
    nidaq_timing: npc_ephys.EphysTimingInfo,
    nidaq_channel: int,
    presentations: Iterable[StimPresentation | None],
    clock: sound_alignment.SampleClock | None = None,
    search_window_sec: tuple[float, float] = (-0.02, 0.25),
    playback_model: sound_alignment.PlaybackModel | None = None,
    num_calibration_trials: int = 12,
    min_envelope_correlation: float = 0.5,
    min_carrier_correlation: float = 0.3,
    onset_correction_sec: float = NIDAQ_SOUND_ONSET_CORRECTION_SEC,
    max_workers: int | None = None,
    **kwargs,
) -> tuple[StimRecording | None, ...]:
    """Sound onsets from the NI-DAQ recording of the speaker signal.

    - `clock`: NI-DAQ sample -> sync time; default is `nidaq_timing` (affine, plus
      dropped samples if available); `get_stim_latencies_from_nidaq_recording`
      passes the barcode-smoothed `get_nidaq_clock`
    - trials whose NI-DAQ segment spans dropped samples get latency NaN
    - `search_window_sec`: onset search range relative to each trigger time
    - `playback_model`: if None, calibrated from `num_calibration_trials` trials
    - trials whose envelope correlation (any sound) or carrier correlation
      (aperiodic sounds only) with the modelled waveform is below
      `min_envelope_correlation` / `min_carrier_correlation` get latency NaN
      (`NullRecording`), e.g. when the speaker signal is missing or a different
      sound was recorded
    - extra kwargs are passed to `sound_alignment.align_sound_waveform`
    """
    presentations = tuple(presentations)
    if clock is None:
        clock = _clock_from_timing(nidaq_timing)
    margin = 0.01  # sec, either side of the search window + waveform
    idx = [i for i, p in enumerate(presentations) if p is not None]

    def read(i: int) -> tuple[int, npt.NDArray[np.float64] | None]:
        p = presentations[i]
        assert p is not None
        t = p.trigger_time_on_sync
        a = int(np.floor(clock.time_to_sample(t + search_window_sec[0] - margin)))
        b = int(
            np.ceil(
                clock.time_to_sample(t + search_window_sec[1] + p.duration + margin)
            )
        )
        if a < 0 or b > nidaq_data.shape[0]:
            return a, None
        samples = np.asarray(nidaq_data[a:b, nidaq_channel], dtype=np.float64)
        return a, samples if samples.any() else None

    segments: dict[int, tuple[int, npt.NDArray[np.float64] | None]] = {}
    if isinstance(nidaq_data, zarr.Array):
        with concurrent.futures.ThreadPoolExecutor(max_workers) as executor:
            for i, segment in zip(idx, executor.map(read, idx)):
                segments[i] = segment
    else:
        segments = {i: read(i) for i in idx}

    def local_timing(i: int) -> tuple[float, float]:
        a, samples = segments[i]
        assert samples is not None
        return clock.local_linear(a, len(samples))

    recordings: list[StimRecording | None] = [None] * len(presentations)
    usable = []
    for i in idx:
        a, samples = segments[i]
        if samples is not None and clock.has_drop_within(a, a + len(samples)):
            logger.warning(
                f"NI-DAQ samples were lost during trial {i} - setting latency=np.nan"
            )
            segments[i] = (a, None)
            recordings[i] = NullRecording(presentation=presentations[i], latency=np.nan)
            continue
        if segments[i][1] is None:
            logger.warning(f"No sound recording for trial {i} - setting latency=np.nan")
            recordings[i] = NullRecording(presentation=presentations[i], latency=np.nan)
        else:
            usable.append(i)
    if not usable:
        return tuple(recordings)

    def p_(i: int) -> StimPresentation:
        p = presentations[i]
        assert p is not None
        return p

    nominal = float(p_(usable[0]).waveform.sampling_rate)
    if playback_model is None:
        cal = [
            usable[j]
            for j in np.linspace(
                0, len(usable) - 1, min(num_calibration_trials, len(usable))
            ).astype(int)
        ]
        timing = [local_timing(i) for i in cal]
        playback_model = sound_alignment.calibrate_playback_model(
            recordings=[segments[i][1] for i in cal],  # type: ignore[misc]
            recording_t0s=[t0 for t0, _ in timing],
            recording_rate=float(np.median([sr for _, sr in timing])),
            waveforms=[p_(i).waveform.samples for i in cal],
            nominal_rate=nominal,
            search_windows=[
                (
                    p_(i).trigger_time_on_sync + search_window_sec[0],
                    p_(i).trigger_time_on_sync + search_window_sec[1],
                )
                for i in cal
            ],
        )

    quality: list[float] = []
    for i in tqdm.tqdm(
        usable, desc="aligning sound waveforms", unit="trial", ncols=80, ascii=False
    ):
        p = p_(i)
        t0, sr = local_timing(i)
        model = playback_model
        if p.waveform.sampling_rate != nominal:
            model = dataclasses.replace(
                playback_model,
                sampling_rate=playback_model.sampling_rate
                * p.waveform.sampling_rate
                / nominal,
            )
        result = sound_alignment.align_sound_waveform(
            recording=segments[i][1],  # type: ignore[arg-type]
            recording_t0=t0,
            recording_rate=sr,
            waveform=p.waveform.samples,
            model=model,
            search_start=p.trigger_time_on_sync + search_window_sec[0],
            search_stop=p.trigger_time_on_sync + search_window_sec[1],
            **kwargs,
        )
        quality.append(result.envelope_correlation)
        if not np.isfinite(result.onset_time) or not (
            result.envelope_correlation >= min_envelope_correlation
            and (
                result.periodic or result.carrier_correlation >= min_carrier_correlation
            )
        ):
            logger.warning(
                f"Sound alignment failed for trial {i} (envelope r="
                f"{result.envelope_correlation:.3f}, carrier r={result.carrier_correlation:.3f}"
                f") - setting latency=np.nan"
            )
            recordings[i] = NullRecording(presentation=p, latency=np.nan)
            continue
        recordings[i] = FlexStimRecording(
            presentation=p,
            onset_time_on_sync=result.onset_time + onset_correction_sec,
        )
    logger.info(
        f"Sound alignment envelope correlation: min={np.nanmin(quality):.3f}, "
        f"median={np.nanmedian(quality):.3f}, model={playback_model}"
    )
    return tuple(recordings)


def xcorr_legacy(
    nidaq_data: npt.NDArray[np.int16],
    nidaq_timing: npc_ephys.EphysTimingInfo,
    nidaq_channel: int,
    presentations: Iterable[StimPresentation | None],
    use_envelope: bool = False,
    padding_sec: float = 0.15,
    **kwargs,
) -> tuple[StimRecording | None, ...]:
    """Original method: raw (or local-max envelope) cross-correlation of the
    ideal waveform, linearly interpolated to the NI-DAQ rate, at integer-sample
    lags. Still used for opto. For sound it fails for pure tones (errors up to
    ~100 ms): see `align_sound`."""
    presentations = tuple(presentations)
    num_presentations = len(tuple(presentations))
    waveform_modality = next(
        p for p in presentations if p is not None
    ).waveform.modality
    recordings: list[StimRecording | None] = [None] * num_presentations
    padding_samples = int(padding_sec * nidaq_timing.sampling_rate)
    xcorr_values: list[float] = []

    for idx, presentation in tqdm.tqdm(
        iterable=enumerate(presentations),
        desc=f"aligning {waveform_modality.name.lower()} waveforms",
        unit="trial",
        total=num_presentations,
        ncols=80,
        ascii=False,
    ):
        if presentation is None:
            continue
        trigger_time_on_nidaq = (
            presentation.trigger_time_on_sync - nidaq_timing.start_time
        )
        onset_sample_on_nidaq = round(
            trigger_time_on_nidaq * nidaq_timing.sampling_rate
        )
        offset_sample_on_nidaq = round(
            (trigger_time_on_nidaq + presentation.duration) * nidaq_timing.sampling_rate
        )

        nidaq_times = (
            np.arange(
                (offset_sample_on_nidaq + padding_samples)
                - (onset_sample_on_nidaq - padding_samples)
            )
            / (nidaq_timing.sampling_rate)
            - padding_sec
        )
        nidaq_samples = nidaq_data[
            onset_sample_on_nidaq
            - padding_samples : offset_sample_on_nidaq
            + padding_samples,
            nidaq_channel,
        ]
        if not nidaq_samples.any():
            if ~np.isnan(xcorr_values).any():
                logger.warning(
                    f"Requested range {onset_sample_on_nidaq} to {offset_sample_on_nidaq} on {nidaq_channel=} is out of bounds: {nidaq_data.shape=}"
                )
            logger.warning(
                f"No sound recording for trial {idx} aud stim ({presentation.trigger_time_on_sync=} s) - setting latency=np.nan"
            )
            xcorr_values.append(np.nan)
            recordings[idx] = NullRecording(
                presentation=presentation,
                latency=np.nan,
            )
            continue

        interp_waveform_times = np.arange(
            0,
            presentation.duration,
            1 / nidaq_timing.sampling_rate,
        )
        interp_waveform_samples = np.interp(
            interp_waveform_times,
            presentation.waveform.timestamps,
            presentation.waveform.samples,
        )

        if use_envelope is False:
            lag, xcorr = _xcorr(nidaq_samples, interp_waveform_samples, nidaq_times)

        elif use_envelope is True:
            _, nidaq_samples_max = find_envelope(nidaq_samples, nidaq_times)
            _, interp_waveform_samples_max = find_envelope(
                interp_waveform_samples, interp_waveform_times
            )

            lag, xcorr = _xcorr(
                nidaq_samples_max, interp_waveform_samples_max, nidaq_times
            )

        # TODO: upsample option
        # interp_nidaq_times = np.arange(
        #     nidaq_times[0],
        #     nidaq_times[-1],
        #     1 / presentation.waveform.sampling_rate,
        # )
        # interp_nidaq_samples = np.interp(
        #     interp_nidaq_times,
        #     nidaq_times,
        #     nidaq_samples,
        # )

        # _,interp_nidaq_samples_max=find_envelope(interp_nidaq_samples,interp_nidaq_times)
        # _,waveform_samples_max=find_envelope(presentation.waveform.samples,presentation.waveform.timestamps)

        # lag, xcorr = _xcorr(interp_nidaq_samples_max, waveform_samples_max, interp_nidaq_times)

        if presentation.waveform.modality is WaveformModality.OPTO:
            active_start, active_stop = _get_waveform_active_interval(
                presentation.waveform
            )
            recordings[idx] = FlexStimRecording(
                presentation=presentation,
                onset_time_on_sync=(
                    presentation.trigger_time_on_sync + lag + active_start
                ),
                offset_time_on_sync=(
                    presentation.trigger_time_on_sync + lag + active_stop
                ),
            )
        else:
            recordings[idx] = FlexStimRecording(
                presentation=presentation,
                latency=lag,
            )

        xcorr_values.append(xcorr)
        # to verify:
        """
        import matplotlib.pyplot as plt
        norm_nidaq_samples = (nidaq_samples - np.mean(nidaq_samples)) / max(abs((nidaq_samples - np.mean(nidaq_samples))))
        norm_waveform_samples = (interp_waveform_samples - np.mean(interp_waveform_samples)) / max(abs((interp_waveform_samples - np.mean(interp_waveform_samples))))
        plt.plot(nidaq_times, norm_nidaq_samples)
        plt.plot(interp_waveform_times + recordings[-1].latency, norm_waveform_samples / max(abs(norm_waveform_samples)))
        plt.title(f"{recordings[-1].latency = }")
        """
    logger.info(
        f"Cross-correlation values: {np.nanmax(xcorr_values)=}, {np.nanmin(xcorr_values)=}, {np.nanmean(xcorr_values)=}"
    )
    return tuple(recordings)


def get_stim_latencies_from_nidaq_recording(
    stim_path: npc_io.PathLike,
    sync: npc_sync.SyncPathOrDataset,
    recording_dirs: Iterable[npc_io.PathLike],
    waveform_type: Literal["sound", "audio", "opto"],
    nidaq_device_name: str | None = None,
    correlation_method: Callable[
        [
            npt.NDArray[np.int16],
            npc_ephys.EphysTimingInfo,
            int,
            Iterable[StimPresentation | None],
            bool,
        ],
        tuple[StimRecording | None, ...],
    ] = xcorr,
    correlation_method_kwargs: dict[str, Any] | None = None,
    use_envelope: bool = False,
) -> tuple[StimRecording | None, ...]:
    """
    >>> stim = 's3://aind-ephys-data/ecephys_668755_2023-08-31_12-33-31/behavior/DynamicRouting1_668755_20230831_131418.hdf5'
    >>> sync = 's3://aind-ephys-data/ecephys_668755_2023-08-31_12-33-31/behavior/20230831T123331.h5'
    >>> recording_dirs = (
    ...     's3://aind-ephys-data/ecephys_668755_2023-08-31_12-33-31/ecephys_clipped/Record Node 102/experiment2/recording1',
    ...     's3://aind-ephys-data/ecephys_668755_2023-08-31_12-33-31/ecephys_clipped/Record Node 103/experiment2/recording1',
    ... )
    >>> recordings = get_stim_latencies_from_nidaq_recording(stim, sync, recording_dirs, waveform_type='sound') # doctest:+ELLIPSIS
    >>> latency = next(_ for _ in recordings if _ is not None).latency
    >>> assert 0 < latency < 0.1
    """
    sync = npc_sync.get_sync_data(sync)
    if not nidaq_device_name:
        nidaq_device = npc_ephys.get_pxi_nidaq_info(recording_dirs)
    else:
        nidaq_device = next(
            npc_ephys.get_ephys_timing_on_pxi(
                recording_dirs=recording_dirs, only_devices_including=nidaq_device_name
            )
        )

    nidaq_timing: npc_ephys.EphysTimingInfoOnSync = npc_ephys.get_ephys_timing_on_sync(
        sync=sync,
        recording_dirs=recording_dirs,
        devices=(nidaq_device,),
    )[0]

    nidaq_data = npc_ephys.get_pxi_nidaq_data(
        *recording_dirs,
        device_name=nidaq_device.device.name,
    )

    nidaq_channel = get_nidaq_channel_for_stim_onset(
        waveform_type, date=sync.start_time.date()
    )

    stim_path = npc_io.from_pathlike(stim_path)
    stim = npc_stim.get_h5_stim_data(stim_path)

    vsyncs = npc_stim.assert_stim_times(
        npc_stim.get_stim_frame_times(stim_path, sync=sync, frame_time_type="vsync")[
            stim_path
        ]
    )

    num_trials = npc_stim.get_num_trials(stim)
    trigger_frames = npc_stim.get_stim_trigger_frames(stim)

    presentations: list[StimPresentation | None] = [None] * num_trials
    waveforms = get_waveforms_from_stim_file(stim, waveform_type)
    for idx, waveform in enumerate(waveforms):
        if waveform is None:
            continue
        # padding should be done by correlation method, when reading data
        presentations[idx] = StimPresentation(
            trial_idx=idx,
            waveform=waveform,
            trigger_time_on_sync=float(vsyncs[trigger_frames[idx]]),
        )

    if not getattr(nidaq_timing, "is_valid", True):
        logger.warning(
            f"NI-DAQ timing on sync failed QC ({getattr(nidaq_timing, 'reason', '')}): "
            f"{waveform_type} latencies set to np.nan"
        )
        return tuple(
            None if p is None else NullRecording(presentation=p, latency=np.nan)
            for p in presentations
        )

    correlation_method_kwargs = dict(correlation_method_kwargs or {})
    if (
        correlation_method is xcorr
        and "clock" not in correlation_method_kwargs
        and "opto" not in waveform_type
    ):
        try:
            correlation_method_kwargs["clock"] = get_nidaq_clock(
                sync, nidaq_device, nidaq_timing
            )
        except Exception as exc:
            logger.warning(
                f"Could not build barcode-smoothed NI-DAQ clock ({exc!r}): using linear timing"
            )

    # run the correlation of presentations with nidaq data
    recordings = correlation_method(
        nidaq_data,
        nidaq_timing,
        nidaq_channel,
        presentations,
        use_envelope,
        **correlation_method_kwargs,
    )

    return recordings


def get_waveforms_from_nidaq_recording(
    start_times_on_sync: Iterable[float],
    duration_sec: float,
    sync: npc_sync.SyncPathOrDataset,
    recording_dirs: Iterable[npc_io.PathLike],
    waveform_type: Literal["sound", "audio", "opto"],
    nidaq_device_name: str | None = None,
    resampling_factor: int | float | None = None,
) -> tuple[SimpleWaveform | None, ...]:
    """
    resulting length of samples will be original * resampling_factor, if not None

    >>> stim = 's3://aind-ephys-data/ecephys_668755_2023-08-31_12-33-31/behavior/DynamicRouting1_668755_20230831_131418.hdf5'
    >>> sync = 's3://aind-ephys-data/ecephys_668755_2023-08-31_12-33-31/behavior/20230831T123331.h5'
    >>> recording_dirs = (
    ...     's3://aind-ephys-data/ecephys_668755_2023-08-31_12-33-31/ecephys_clipped/Record Node 102/experiment2/recording1',
    ...     's3://aind-ephys-data/ecephys_668755_2023-08-31_12-33-31/ecephys_clipped/Record Node 103/experiment2/recording1',
    ... )
    >>> w = get_waveforms_from_nidaq_recording([100, 500], 1, sync, recording_dirs, 'sound', resampling_factor=.1) # doctest:+ELLIPSIS
    """
    start_times_on_sync = np.fromiter(start_times_on_sync, dtype=float)
    sync = npc_sync.get_sync_data(sync)
    if not nidaq_device_name:
        nidaq_device = npc_ephys.get_pxi_nidaq_info(recording_dirs)
    else:
        nidaq_device = next(
            npc_ephys.get_ephys_timing_on_pxi(
                recording_dirs=recording_dirs, only_devices_including=nidaq_device_name
            )
        )

    nidaq_timing: npc_ephys.EphysTimingInfoOnSync = npc_ephys.get_ephys_timing_on_sync(
        sync=sync,
        recording_dirs=recording_dirs,
        devices=(nidaq_device,),
    )[0]

    nidaq_data = npc_ephys.get_pxi_nidaq_data(
        *recording_dirs,
        device_name=nidaq_device.device.name,
    )
    nidaq_channel = get_nidaq_channel_for_stim_onset(
        waveform_type, date=sync.start_time.date()
    )
    # convert times on sync to sample indices on nidaq (accounting for dropped samples)
    sample_float = _clock_from_timing(nidaq_timing).time_to_sample(
        start_times_on_sync
    )
    # -1 marks invalid (nan) times: rejected below with out-of-range requests
    nidaq_start_samples = np.where(
        np.isfinite(sample_float), np.around(sample_float), -1
    ).astype(int)
    nidaq_duration_samples = round(duration_sec * nidaq_timing.sampling_rate)

    def _get_waveform(
        start_sample: int,
        start_time: float,
    ) -> SimpleWaveform | None:
        if (
            start_sample < 0
            or start_sample + nidaq_duration_samples > nidaq_data.shape[0]
        ):
            # a negative start would wrap around to the end of the array
            logger.warning(
                f"Requested range {start_sample} to {start_sample + nidaq_duration_samples} is outside the recording: {nidaq_data.shape=}"
            )
            return None
        nidaq_samples = nidaq_data[
            start_sample : start_sample + nidaq_duration_samples,
            nidaq_channel,
        ]
        if not nidaq_samples.any():
            logger.warning(
                f"Requested range {start_sample} to {start_sample + nidaq_duration_samples} on {nidaq_channel=} is out of bounds: {nidaq_data.shape=}"
            )
            return None
        else:
            if resampling_factor:
                nidaq_samples = scipy.signal.resample(
                    nidaq_samples,
                    int(len(nidaq_samples) * resampling_factor),
                )
                sampling_rate = nidaq_timing.sampling_rate * resampling_factor
            else:
                sampling_rate = nidaq_timing.sampling_rate
            return SimpleWaveform(
                name=f"{start_time:.3f} s",
                modality=WaveformModality.from_factory(waveform_type),
                sampling_rate=sampling_rate,
                samples=nidaq_samples,  # type: ignore[arg-type]
            )

    waveforms: list[SimpleWaveform | None]
    use_threading = isinstance(nidaq_data, zarr.Array)
    if use_threading:
        waveforms = [None] * len(nidaq_start_samples)
        with concurrent.futures.ThreadPoolExecutor() as executor:
            future_to_idx = {}
            for idx, (start_sample, start_time) in enumerate(
                zip(nidaq_start_samples, start_times_on_sync)
            ):
                future = executor.submit(
                    _get_waveform, start_sample=start_sample, start_time=start_time
                )
                future_to_idx[future] = idx
            for future in tqdm.tqdm(
                iterable=concurrent.futures.as_completed(future_to_idx),
                desc=f"fetching data from {nidaq_device.device.name}",
                unit="segments",
                total=len(nidaq_start_samples),
                ncols=80,
                ascii=False,
            ):
                idx = future_to_idx[future]
                waveforms[idx] = future.result()
        if all(w is None for w in waveforms):
            logger.warning(
                f"No sound recording for any of the requested ranges {nidaq_start_samples} to {nidaq_start_samples + nidaq_duration_samples} on {nidaq_channel=} - setting latency=np.nan"
            )
    else:
        waveforms = []
        for start_sample, start_time in tqdm.tqdm(
            iterable=zip(nidaq_start_samples, start_times_on_sync),
            desc=f"fetching data from {nidaq_device.device.name}",
            unit="segments",
            total=len(nidaq_start_samples),
            ncols=80,
            ascii=False,
        ):
            waveforms.append(_get_waveform(start_sample, start_time))

    assert len(waveforms) == len(start_times_on_sync)
    return tuple(waveforms)


class MissingSyncLineError(IndexError):
    pass


def get_stim_latencies_from_sync(
    stim_path: npc_io.PathLike,
    sync: npc_sync.SyncPathOrDataset,
    waveform_type: Literal["sound", "audio", "opto"],
    line_index_or_label: int | str | None = None,
    trial_indices: Iterable[int] | None = None,
) -> tuple[StimRecording | None, ...]:
    """Get stimulus timing from a hardware marker line on sync.

    Each trial is matched to the first rising edge on the line after its trigger, so
    every trial processed must have produced an edge on this line. When trials for
    different devices are interleaved (eg OptoTagging with laser_488 and laser_633 on
    separate sync lines), pass `trial_indices` for the trials that drove this line:
    other trials are skipped (None), rather than being matched to a later trial's edge.

    Opto offsets use the falling edge nearest the reconstructed end of active
    output, bounded before the next onset. If an opto falling edge is missing,
    the offset falls back to the recorded onset plus that trial's nominal
    ``trialOptoDur``. This deliberately avoids using the generated opto
    command-buffer duration, which also contains delay, ramp, and terminal
    samples.

    >>> stim = 's3://aind-ephys-data/ecephys_668755_2023-08-31_12-33-31/behavior/DynamicRouting1_668755_20230831_131418.hdf5'
    >>> sync = 's3://aind-ephys-data/ecephys_668755_2023-08-31_12-33-31/behavior/20230831T123331.h5'
    >>> latencies = get_stim_latencies_from_sync(stim, sync, waveform_type='sound')
    >>> assert 0 < next(_.latency for _ in latencies if _ is not None) < 0.1
    """
    stim = npc_stim.get_h5_stim_data(stim_path)
    sync = npc_sync.get_sync_data(sync)
    if line_index_or_label is None:
        try:
            line_index_or_label = sync.get_line_for_stim_onset(waveform_type)
        except ValueError as exc:
            raise MissingSyncLineError(
                f"{waveform_type=} not found on sync (see original exception above)"
            ) from exc
    if not sync.get_rising_edges(line_index_or_label).any():
        raise MissingSyncLineError(
            f"No edges found for {line_index_or_label = } in {sync = }"
        )
    vsyncs = npc_stim.assert_stim_times(
        npc_stim.get_stim_frame_times(stim_path, sync=sync, frame_time_type="vsync")[
            stim_path
        ]
    )
    trigger_times = tuple(
        vsyncs[idx] if idx is not None else None
        for idx in npc_stim.get_stim_trigger_frames(stim_path, stim_type=waveform_type)
    )
    stim_onsets = sync.get_rising_edges(line_index_or_label, units="seconds")
    stim_offsets = (
        sync.get_falling_edges(line_index_or_label, units="seconds")
        if "opto" in waveform_type
        else np.array([])
    )
    included = None if trial_indices is None else {int(i) for i in trial_indices}
    recordings: list[StimRecording | None] = [None] * len(trigger_times)
    for idx, (trigger_time, waveform) in enumerate(
        zip(trigger_times, get_waveforms_from_stim_file(stim, waveform_type))
    ):
        if waveform is None or (included is not None and idx not in included):
            continue
        assert trigger_time is not None
        onset_idx = np.searchsorted(stim_onsets, trigger_time, side="right")
        onset_following_trigger = stim_onsets[onset_idx]

        offset_time_on_sync = None
        if "opto" in waveform_type:
            first_offset_idx = np.searchsorted(
                stim_offsets, onset_following_trigger, side="right"
            )
            next_onset = (
                stim_onsets[onset_idx + 1]
                if onset_idx + 1 < len(stim_onsets)
                else np.inf
            )
            end_offset_idx = np.searchsorted(stim_offsets, next_onset, side="left")
            candidate_offsets = stim_offsets[first_offset_idx:end_offset_idx]
            if candidate_offsets.size:
                active_start, active_stop = _get_waveform_active_interval(waveform)
                expected_offset = onset_following_trigger + active_stop - active_start
                offset_time_on_sync = candidate_offsets[
                    np.argmin(np.abs(candidate_offsets - expected_offset))
                ]
            else:
                nominal_duration = float(np.asarray(stim["trialOptoDur"][idx]).flat[0])
                offset_time_on_sync = onset_following_trigger + nominal_duration
                logger.warning(
                    "No falling edge found for opto trial %d after onset %.6f s; "
                    "using nominal trialOptoDur %.6f s",
                    idx,
                    onset_following_trigger,
                    nominal_duration,
                )

        recordings[idx] = FlexStimRecording(
            presentation=StimPresentation(
                trial_idx=idx,
                waveform=waveform,
                trigger_time_on_sync=float(trigger_time),
            ),
            latency=onset_following_trigger - trigger_time,
            offset_time_on_sync=offset_time_on_sync,
        )
    return tuple(recordings)


def get_nidaq_channel_for_stim_onset(
    waveform_type: str | Literal["sound", "audio", "opto"],
    date: datetime.date | None = None,
) -> int:
    if any(label in waveform_type for label in ("aud", "sound")):
        return 1
    elif "opto" in waveform_type:
        return 5
    else:
        raise ValueError(f"Unexpected value: {waveform_type = }")


if __name__ == "__main__":
    from npc_samstim import testmod

    testmod()
