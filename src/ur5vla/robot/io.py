"""The controller's digital and analog I/O, under the pendant's own names (`ur5vla io`).

Read from RTDE's output fields and written through its input registers, both of which the
controller handles itself. No control script is uploaded and none has to be running, so this
neither takes control of the arm nor disturbs a run that already has it, and it works with no
External Control URCap program on the pendant. The write interface is opened only when something
is actually being set, so watching is read-only in fact and not merely by intent.

    DI0..DI7  standard digital in      DO0..DO7  standard digital out
    CI0..CI7  configurable digital in  CO0..CO7  configurable digital out
    TI0..TI1  tool digital in          TO0..TO1  tool digital out
    AI0..AI1  standard analog in       AO0..AO1  standard analog out

ur_rtde numbers every digital line in ONE id space -- 0-7 standard, 8-15 configurable, 16-17 tool,
for inputs and outputs alike -- which BANKS maps those names onto.

Analog is asymmetric, and that is the controller's doing rather than ours: a reading comes back in
the domain's own units (volts, or milliamps where the output is configured for current), while a
command is a FRACTION of the span, 0..1. So `AO0=2.5V` goes out as 0.25 and reads back as 2.5.
SPANS holds the two domains; the pendant decides which one an output is in, and nothing in RTDE
reports that choice, so `mA` has to be said explicitly.

The control box powers the standard and configurable I/O, so those read and write with the ARM
powered off -- `ur5vla io` works from the pendant's Initialize screen. The tool connector is on the
arm and does not: TI/TO stay low until the arm is powered on.
"""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from ..config import RobotConfig
from .arm import RTDE_PORT, ArmError, _check_reachable

log = logging.getLogger(__name__)

# (input prefix, output prefix, first ur_rtde id, how many lines).
BANKS = (('DI', 'DO', 0, 8), ('CI', 'CO', 8, 8), ('TI', 'TO', 16, 2))
ANALOG_N = 2                                # AI0/AI1 and AO0/AO1
SPANS = {'V': (0.0, 10.0), 'mA': (4.0, 20.0)}   # analog domains: a command is a fraction of this
DEFAULT_UNIT = 'V'
SETTABLE = ('DO', 'CO', 'TO', 'AO')         # the rest are inputs
HIGH = ('1', 'on', 'high', 'true', 'yes')
LOW = ('0', 'off', 'low', 'false', 'no')
# Analog readings wander by a few millivolts; only a move at least this big counts as a change.
ANALOG_EPS = 0.05

LEGEND = ("bits are 0..7 left to right, '1' high and '.' low; analog in volts, or mA where the "
          "output is configured for current")

# name -> (prefix, index within its bank, ur_rtde id)
_DIGITAL: dict[str, tuple[str, int, int]] = {}
for _in, _out, _first, _n in BANKS:
    for _i in range(_n):
        _DIGITAL[f'{_in}{_i}'] = (_in, _i, _first + _i)
        _DIGITAL[f'{_out}{_i}'] = (_out, _i, _first + _i)
_ANALOG: dict[str, tuple[str, int]] = {f'{p}{i}': (p, i) for p in ('AI', 'AO') for i in range(ANALOG_N)}

SETTABLE_HELP = 'DO0-7, CO0-7, TO0-1 (1/0, on/off) and AO0-1 (e.g. 2.5V, or 12mA in current mode)'


@dataclass(frozen=True)
class Setting:
    """One `--set NAME=VALUE`, parsed and range-checked before anything connects."""
    name: str
    on: bool | None = None          # digital lines
    value: float | None = None      # analog lines, in `unit`
    unit: str = ''

    @property
    def digital(self) -> bool:
        return self.on is not None

    @property
    def ratio(self) -> float:
        """An analog command as the fraction of the span that the controller wants."""
        lo, hi = SPANS[self.unit]
        return (self.value - lo) / (hi - lo)

    def __str__(self) -> str:
        return f'{self.name}={"high" if self.on else "low"}' if self.digital \
            else f'{self.name}={self.value:g}{self.unit}'


def _split_unit(value: str) -> tuple[float, str]:
    text, unit = value.strip(), DEFAULT_UNIT
    for suffix in ('mA', 'V'):
        if text.lower().endswith(suffix.lower()):
            unit, text = suffix, text[:-len(suffix)].strip()
            break
    try:
        return float(text), unit
    except ValueError:
        raise ValueError(f'{value!r} is not a number of volts or milliamps (e.g. 2.5V, 12mA)') from None


def parse_setting(text: str) -> Setting:
    """`DO3=1`, `to0=off`, `AO0=2.5V`, `AO1=12mA` -> Setting. ValueError, said plainly, otherwise."""
    name, sep, value = text.partition('=')
    name, value = name.strip().upper(), value.strip()
    if not sep or not value:
        raise ValueError(f'--set wants NAME=VALUE, e.g. DO0=1 or AO0=2.5V; got {text!r}')
    known = _DIGITAL.get(name) or _ANALOG.get(name)
    if known is None:
        raise ValueError(f'no I/O line is named {name}; settable ones are {SETTABLE_HELP}')
    if known[0] not in SETTABLE:
        raise ValueError(f'{name} is an input and cannot be set; settable lines are {SETTABLE_HELP}')
    if name in _DIGITAL:
        low = value.lower()
        if low in HIGH or low in LOW:
            return Setting(name, on=low in HIGH)
        raise ValueError(f'{name} is a digital output: set it to one of {", ".join(HIGH)} or '
                         f'{", ".join(LOW)}, not {value!r}')
    number, unit = _split_unit(value)
    lo, hi = SPANS[unit]
    if not lo <= number <= hi:
        raise ValueError(f'{name}: {number:g}{unit} is outside the analog output\'s '
                         f'{lo:g}..{hi:g} {unit} span')
    return Setting(name, value=number, unit=unit)


@dataclass(frozen=True)
class IOReading:
    """Every line at one instant: digital by name, analog in the domain's own units."""
    digital: dict[str, bool] = field(default_factory=dict)
    analog: dict[str, float] = field(default_factory=dict)
    t: float = 0.0                  # time.time() when it was read

    def changed(self, prev: IOReading | None) -> list[str]:
        """The lines that differ from `prev`, analog only beyond ANALOG_EPS of noise."""
        if prev is None:
            return []
        names = [n for n, v in self.digital.items() if prev.digital.get(n, v) != v]
        names += [n for n, v in self.analog.items() if abs(v - prev.analog.get(n, v)) > ANALOG_EPS]
        return names

    def _bits(self, prefix: str, n: int) -> str:
        return ''.join('1' if self.digital.get(f'{prefix}{i}') else '.' for i in range(n))

    def _mark(self, name: str) -> str:
        if name in self.digital:
            return f'{name} {"high" if self.digital[name] else "low"}'
        return f'{name} {self.analog[name]:.2f}'

    def text(self, prev: IOReading | None = None) -> str:
        """One line, with what moved since `prev` named at the end."""
        stamp = time.strftime('%H:%M:%S', time.localtime(self.t)) + f'{self.t % 1:.1f}'[1:]
        ins = '  '.join(f'{b[0]} {self._bits(b[0], b[3])}' for b in BANKS)
        outs = '  '.join(f'{b[1]} {self._bits(b[1], b[3])}' for b in BANKS)
        analog = {p: ' '.join(f'{self.analog.get(f"{p}{i}", 0.0):5.2f}' for i in range(ANALOG_N))
                  for p in ('AI', 'AO')}
        line = f'{stamp}  in  {ins}  AI {analog["AI"]}   out  {outs}  AO {analog["AO"]}'
        marks = self.changed(prev)
        return line + ('   ' + ', '.join(self._mark(n) for n in marks) if marks else '')


class ArmIO(ABC):
    """read_only defaults to True everywhere: setting an output is a deliberate act, and an
    unasked-for write interface is one more RTDE client on the controller for no reason."""

    @abstractmethod
    def connect(self, read_only: bool = True) -> None: ...

    @abstractmethod
    def close(self) -> None: ...

    @abstractmethod
    def read(self) -> IOReading: ...

    @abstractmethod
    def apply(self, setting: Setting) -> None:
        """Drive one output. ArmError if connected read-only or the controller refused it."""


class RTDEArmIO(ArmIO):
    """The real controller, over RTDE. Reading needs only the receive interface, which is passive:
    it runs happily alongside a control script, a run of ours, or a program on the pendant."""

    def __init__(self, cfg: RobotConfig):
        self.cfg = cfg
        self._r = None              # RTDEReceiveInterface
        self._w = None              # RTDEIOInterface, only when writing

    def connect(self, read_only: bool = True) -> None:
        try:
            from rtde_io import RTDEIOInterface
            from rtde_receive import RTDEReceiveInterface
        except ImportError as exc:
            raise ArmError('ur_rtde is not installed in this environment') from exc
        _check_reachable(self.cfg.ip, RTDE_PORT, self.cfg.connect_timeout_s)
        if self._r is None:
            log.info('reading I/O from the UR at %s', self.cfg.ip)
            self._r = RTDEReceiveInterface(self.cfg.ip, self.cfg.rate_hz)
        if not read_only and self._w is None:
            self._w = RTDEIOInterface(self.cfg.ip)

    def close(self) -> None:
        for part in (self._w, self._r):
            if part is not None:
                try:
                    part.disconnect()
                except Exception as exc:
                    log.warning('io close: disconnect failed: %s', exc)
        self._r = self._w = None

    def read(self) -> IOReading:
        r = self._r
        di, do = r.getActualDigitalInputBits(), r.getActualDigitalOutputBits()
        digital = {}
        for in_p, out_p, first, n in BANKS:
            for i in range(n):
                digital[f'{in_p}{i}'] = bool(di >> (first + i) & 1)
                digital[f'{out_p}{i}'] = bool(do >> (first + i) & 1)
        analog = {'AI0': r.getStandardAnalogInput0(), 'AI1': r.getStandardAnalogInput1(),
                  'AO0': r.getStandardAnalogOutput0(), 'AO1': r.getStandardAnalogOutput1()}
        return IOReading(digital, analog, time.time())

    def apply(self, setting: Setting) -> None:
        if self._w is None:
            raise ArmError(f'cannot set {setting.name}: the I/O is connected read-only')
        if setting.digital:
            prefix, index, _ = _DIGITAL[setting.name]
            send = {'DO': self._w.setStandardDigitalOut,
                    'CO': self._w.setConfigurableDigitalOut,
                    'TO': self._w.setToolDigitalOut}[prefix]
            ok = send(index, bool(setting.on))
        else:
            index = _ANALOG[setting.name][1]
            send = self._w.setAnalogOutputCurrent if setting.unit == 'mA' \
                else self._w.setAnalogOutputVoltage
            ok = send(index, setting.ratio)
        if not ok:
            raise ArmError(f'the controller refused {setting}')


class SimArmIO(ArmIO):
    """Dry run: inputs stay low, outputs hold whatever was last set (analog in the unit it was
    given, since nothing here converts a domain the pendant would have chosen)."""

    def __init__(self):
        self.digital = dict.fromkeys(_DIGITAL, False)
        self.analog = dict.fromkeys(_ANALOG, 0.0)
        self._read_only = True

    def connect(self, read_only: bool = True) -> None:
        self._read_only = read_only

    def close(self) -> None:
        pass

    def read(self) -> IOReading:
        return IOReading(dict(self.digital), dict(self.analog), time.time())

    def apply(self, setting: Setting) -> None:
        if self._read_only:
            raise ArmError(f'cannot set {setting.name}: the I/O is connected read-only')
        if setting.digital:
            self.digital[setting.name] = bool(setting.on)
        else:
            self.analog[setting.name] = float(setting.value)


def make_io(cfg: RobotConfig, dry_run: bool) -> ArmIO:
    return SimArmIO() if dry_run else RTDEArmIO(cfg)
