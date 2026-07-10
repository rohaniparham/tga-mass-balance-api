import numpy as np

from tga.parser import parse_trios_txt


def test_parser_minimal_four_column_txt():
    text = """Sample Name: Si-C demo
Sample Mass: 4.384836 mg
Run Date: 2026-07-10
Procedure: Ramp 10 C/min
[step]
Time\tTemperature\tHeat Flow\tWeight
min\t°C\tW/g\t%
0\t25\t0.01\t100
1\t35\t0.02\t99.8
2\t45\t0.03\t99.2
"""
    parsed = parse_trios_txt(text, "minimal.txt")
    assert parsed.metadata["filename"] == "minimal.txt"
    assert parsed.metadata["sample_name"] == "Si-C demo"
    assert parsed.metadata["sample_mass_mg"] == 4.384836
    assert parsed.row_count == 3
    assert np.allclose(parsed.signals["weight_pct"], [100, 99.8, 99.2])
    assert not parsed.has_instrument_dtg


def test_parser_full_signal_with_derivative_weight():
    text = """Sample: Full export
[Step 1]
Time\tTemperature\tWeight\tWeight mg\tWeight Change\tDeriv. Weight\tTemperature Rate\tStep time\tSample Flow\tBalance Flow\tSet Point Temperature\tTemperature Difference\tWeight Corrected Heat Flow
min\t°C\t%\tmg\t%\t%/°C\t°C/min\tmin\tmL/min\tmL/min\t°C\t°C\tW/g
0\t25\t100\t4.3\t0\t-0.01\t10\t0\t50\t20\t25\t0\t0.1
1\t35\t99\t4.25\t-1\t-0.02\t10\t1\t50\t20\t35\t0\t0.2
2\t45\t98\t4.21\t-2\t-0.01\t10\t2\t50\t20\t45\t0\t0.1
"""
    parsed = parse_trios_txt(text)
    assert parsed.has_instrument_dtg
    assert np.allclose(parsed.signals["dtg_instrument_pct_per_c"], [-0.01, -0.02, -0.01])
    assert parsed.signals["weight_mg"] is not None
    assert parsed.signals["sample_flow_ml_min"] is not None
    assert parsed.signals["setpoint_c"] is not None
    assert "Weight Corrected Heat Flow" in parsed.raw_columns


def test_parser_converts_derivative_weight_per_minute():
    text = """[step]
Time\tTemperature\tWeight\tDeriv. Weight\tTemperature Rate
min\t°C\t%\t%/min\t°C/min
0\t25\t100\t-0.2\t10
1\t35\t99\t-0.4\t10
2\t45\t98\t-0.2\t10
"""
    parsed = parse_trios_txt(text)
    assert np.allclose(parsed.signals["dtg_instrument_pct_per_c"], [-0.02, -0.04, -0.02])
    assert parsed.units["dtg_instrument_pct_per_c"] == "%/°C"
