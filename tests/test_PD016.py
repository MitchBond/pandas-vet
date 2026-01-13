"""
Test to check for `.apply()` method with axis=1 parameter.

Using .apply() with axis=1 (row-wise operations) is often inefficient compared
to vectorized operations or other pandas methods. It essentially iterates over
rows, which defeats the purpose of vectorized operations that make pandas fast.

Disapproved:
    df.apply(lambda x: x['col1'] + x['col2'], axis=1)
    df.apply(func, axis=1)

Approved:
    df['result'] = df['col1'] + df['col2']  # vectorized
    df.apply(lambda x: x.sum())  # axis=0 (default)
    df.apply(lambda x: x + 1)  # column-wise operation
"""

import ast

from pandas_vet import PD016, VetPlugin


def test_PD016_pass():
    """Test that .apply() without axis parameter does not result in an error."""
    statement = "df.apply(lambda x: x + 1)"
    tree = ast.parse(statement)
    actual = list(VetPlugin(tree).run())
    expected = []
    assert actual == expected


def test_PD016_pass_axis_0():
    """Test that .apply() with axis=0 does not result in an error."""
    statement = "df.apply(lambda x: x.sum(), axis=0)"
    tree = ast.parse(statement)
    actual = list(VetPlugin(tree).run())
    expected = []
    assert actual == expected


def test_PD016_pass_series_apply():
    """Test that Series.apply() does not result in an error."""
    statement = "df['column'].apply(lambda x: x * 2)"
    tree = ast.parse(statement)
    actual = list(VetPlugin(tree).run())
    expected = []
    assert actual == expected


def test_PD016_pass_other_function():
    """Test that non-apply function calls don't trigger the rule."""
    statement = "df.transform(func, axis=1)"
    tree = ast.parse(statement)
    actual = list(VetPlugin(tree).run())
    expected = []
    assert actual == expected


def test_PD016_fail_axis_1():
    """Test that .apply(axis=1) generates an error."""
    statement = "df.apply(lambda x: x['a'] + x['b'], axis=1)"
    tree = ast.parse(statement)
    actual = list(VetPlugin(tree).run())
    expected = [PD016(1, 0)]
    assert actual == expected


def test_PD016_fail_axis_1_with_function():
    """Test that .apply(func, axis=1) generates an error."""
    statement = "df.apply(my_func, axis=1)"
    tree = ast.parse(statement)
    actual = list(VetPlugin(tree).run())
    expected = [PD016(1, 0)]
    assert actual == expected


def test_PD016_fail_axis_1_with_additional_args():
    """Test that .apply() with axis=1 and other args generates an error."""
    statement = "df.apply(lambda row: row.sum(), axis=1, args=(1,))"
    tree = ast.parse(statement)
    actual = list(VetPlugin(tree).run())
    expected = [PD016(1, 0)]
    assert actual == expected


def test_PD016_fail_axis_1_assigned():
    """Test that assigned .apply(axis=1) generates an error."""
    statement = "result = df.apply(lambda x: x.max() - x.min(), axis=1)"
    tree = ast.parse(statement)
    actual = list(VetPlugin(tree).run())
    expected = [PD016(1, 9)]
    assert actual == expected
