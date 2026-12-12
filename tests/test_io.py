"""The controller's I/O (`ur5vla io`): parsing and range-checking a --set before anything
connects, the one id space ur_rtde packs all three digital banks into, the analog ratio/units
asymmetry, change detection while watching, and the dry-run stand-in."""

import pytest

from ur5vla.config import RobotConfig
from ur5vla.robot import ArmError, SimArmIO, make_io
from ur5vla.robot.io import BANKS, IOReading, RTDEArmIO, Setting, parse_setting


# ---- parsing ----

def test_digital_forms_and_case():
    for text in ('DO0=1', 'do0=on', 'DO0=HIGH', 'Do0=true', 'DO0=yes'):
        s = parse_setting(text)
        assert s.name == 'DO0' and s.digital and s.on is True, text
    for text in ('DO0=0', 'do0=off', 'DO0=low', 'DO0=false', 'DO0=no'):
        assert parse_setting(text).on is False, text


def test_whitespace_and_every_settable_bank():
    assert parse_setting('  TO1 = off ').name == 'TO1'
    for name in ('DO7', 'CO7', 'TO1'):
        assert parse_setting(f'{name}=1').on is True
    assert parse_setting('AO1=0V').name == 'AO1'


def test_analog_units_and_ratio():
    """A command is a FRACTION of the span; the number the operator types is in the domain."""
    volts = parse_setting('AO0=2.5')                    # volts by default
    assert volts.unit == 'V' and volts.value == 2.5 and volts.ratio == pytest.approx(0.25)
    assert parse_setting('AO0=10V').ratio == pytest.approx(1.0)
    assert parse_setting('AO0=0V').ratio == pytest.approx(0.0)
    for text in ('AO1=12mA', 'AO1=12MA', 'AO1=12 mA'):
        amps = parse_setting(text)
        assert amps.unit == 'mA' and amps.ratio == pytest.approx(0.5), text
    assert parse_setting('AO1=4mA').ratio == pytest.approx(0.0)
    assert parse_setting('AO1=20mA').ratio == pytest.approx(1.0)


@pytest.mark.parametrize('text, says', [
    ('DI0=1', 'is an input'),                   # inputs are not settable
    ('CI3=1', 'is an input'),
    ('TI0=1', 'is an input'),
    ('AI0=1V', 'is an input'),
    ('DO9=1', 'no I/O line is named'),          # out of range for its bank
    ('CO8=1', 'no I/O line is named'),
    ('TO2=1', 'no I/O line is named'),
    ('AO2=1V', 'no I/O line is named'),
    ('NOPE=1', 'no I/O line is named'),
    ('DO0=maybe', 'digital output'),            # not a level
    ('DO0', 'NAME=VALUE'),                      # no value at all
    ('DO0=', 'NAME=VALUE'),
    ('AO0=99V', 'outside'),                     # past the span, caught before connecting
    ('AO0=-1V', 'outside'),
    ('AO0=25mA', 'outside'),
    ('AO0=3mA', 'outside'),                     # below the 4 mA floor of the current domain
    ('AO0=abcV', 'not a number'),
])
def test_rejected_before_anything_connects(text, says):
    with pytest.raises(ValueError, match=says):
        parse_setting(text)


# ---- the id space ur_rtde packs the banks into ----

class FakeReceive:
    """Stands in for RTDEReceiveInterface: 0-7 standard, 8-15 configurable, 16-17 tool."""

    def __init__(self, di=0, do=0, analog=(0.0, 0.0, 0.0, 0.0)):
        self.di, self.do, self.analog = di, do, analog

    def getActualDigitalInputBits(self):
        return self.di

    def getActualDigitalOutputBits(self):
        return self.do

    def getStandardAnalogInput0(self):
        return self.analog[0]

    def getStandardAnalogInput1(self):
        return self.analog[1]

    def getStandardAnalogOutput0(self):
        return self.analog[2]

    def getStandardAnalogOutput1(self):
        return self.analog[3]


def read_with(di=0, do=0, analog=(0.0, 0.0, 0.0, 0.0)) -> IOReading:
    io = RTDEArmIO(RobotConfig())
    io._r = FakeReceive(di, do, analog)
    return io.read()


@pytest.mark.parametrize('bit, name', [
    (0, 'DI0'), (7, 'DI7'),             # standard
    (8, 'CI0'), (15, 'CI7'),            # configurable
    (16, 'TI0'), (17, 'TI1'),           # tool
])
def test_each_input_bank_lands_where_the_pendant_names_it(bit, name):
    reading = read_with(di=1 << bit)
    assert reading.digital[name] is True
    assert [n for n, v in reading.digital.items() if v] == [name], 'only that one line'


@pytest.mark.parametrize('bit, name', [(0, 'DO0'), (8, 'CO0'), (16, 'TO0'), (17, 'TO1')])
def test_outputs_use_the_same_id_space(bit, name):
    assert read_with(do=1 << bit).digital[name] is True


def test_inputs_and_outputs_do_not_bleed_into_each_other():
    reading = read_with(di=0b1, do=0b10)
    assert reading.digital['DI0'] and reading.digital['DO1']
    assert not reading.digital['DO0'] and not reading.digital['DI1']


def test_analog_is_reported_as_the_controller_gives_it():
    """Readings are in volts/amps, NOT the 0..1 ratio a command uses."""
    reading = read_with(analog=(0.15, 0.18, 7.5, 0.0))
    assert reading.analog == {'AI0': 0.15, 'AI1': 0.18, 'AO0': 7.5, 'AO1': 0.0}


def test_every_line_is_present_in_a_reading():
    reading = read_with()
    assert len(reading.digital) == 2 * sum(b[3] for b in BANKS) == 36
    assert len(reading.analog) == 4


# ---- watching ----

def test_changed_names_only_what_moved():
    before, after = read_with(di=0), read_with(di=0b101)
    assert sorted(after.changed(before)) == ['DI0', 'DI2']
    assert after.changed(after) == []
    assert after.changed(None) == [], 'the first reading has nothing to differ from'


def test_analog_noise_is_not_a_change_but_a_real_move_is():
    before = read_with(analog=(0.15, 0.0, 0.0, 0.0))
    assert read_with(analog=(0.17, 0.0, 0.0, 0.0)).changed(before) == [], 'a few mV of wander'
    assert read_with(analog=(2.50, 0.0, 0.0, 0.0)).changed(before) == ['AI0']


def test_text_reads_left_to_right_from_line_0():
    text = read_with(do=0b10, di=1 << 16).text()
    assert 'DO .1......' in text and 'TI 1.' in text and 'DI ........' in text
    assert 'AI  0.00  0.00' in text


def test_text_names_what_changed_at_the_end():
    before = read_with()
    text = read_with(do=0b1, analog=(0.0, 0.0, 2.5, 0.0)).text(before)
    assert text.endswith('DO0 high, AO0 2.50')
    assert read_with().text(before).endswith('AO  0.00  0.00'), 'nothing changed: no tail'


# ---- the dry-run stand-in ----

def test_sim_refuses_to_write_until_asked_to():
    io = make_io(RobotConfig(), dry_run=True)
    assert isinstance(io, SimArmIO)
    io.connect()                                    # read-only by default
    with pytest.raises(ArmError, match='read-only'):
        io.apply(parse_setting('DO0=1'))
    assert io.read().digital['DO0'] is False


def test_sim_holds_what_was_set():
    io = make_io(RobotConfig(), dry_run=True)
    io.connect(read_only=False)
    io.apply(parse_setting('DO3=1'))
    io.apply(parse_setting('AO0=2.5V'))
    reading = io.read()
    assert reading.digital['DO3'] is True and reading.analog['AO0'] == 2.5
    io.apply(parse_setting('DO3=0'))
    assert io.read().digital['DO3'] is False
    assert io.read().digital['DI0'] is False, 'inputs stay low in a dry run'
    io.close()


def test_real_io_refuses_to_write_when_connected_read_only():
    io = RTDEArmIO(RobotConfig())
    io._r = FakeReceive()                           # connected, but no write interface
    with pytest.raises(ArmError, match='read-only'):
        io.apply(parse_setting('DO0=1'))


def test_make_io_picks_the_real_one_off_a_dry_run():
    assert isinstance(make_io(RobotConfig(), dry_run=False), RTDEArmIO)


# ---- what the command ships with ----

def test_shipped_defaults():
    from ur5vla.cli import build_parser
    args = build_parser().parse_args(['io'])
    assert args.set is None, 'no --set: the connection is read-only'
    assert args.hold is False and args.once is False
    assert args.interval == 0.05, 'fast enough to catch a short pulse while watching'


def test_set_is_repeatable_and_kept_in_order():
    from ur5vla.cli import build_parser
    args = build_parser().parse_args(['io', '--set', 'DO0=1', '--set', 'AO0=2.5V'])
    assert args.set == ['DO0=1', 'AO0=2.5V']
    assert [str(parse_setting(s)) for s in args.set] == ['DO0=high', 'AO0=2.5V']


def test_setting_str_is_readable():
    assert str(Setting('DO0', on=False)) == 'DO0=low'
    assert str(parse_setting('AO1=12mA')) == 'AO1=12mA'
