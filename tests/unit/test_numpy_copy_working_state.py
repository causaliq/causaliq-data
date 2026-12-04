"""
Tests for NumPy data adapter copy_working_state method.

A copy shares the data array so a cached dataset is read and held once,
while its sample size, working sample and value counts stay private to
the caller. These tests pin that separation for both dataset types.
"""

import pytest
from numpy import array

from causaliq_data import NumPy


@pytest.fixture  # categorical AB, 3 rows
def categorical() -> NumPy:
    data = array([[1, 1], [1, 0], [0, 0]], dtype="uint8")
    col_values = {"A": ("1", "0"), "B": ("1", "0")}
    return NumPy(data, "categorical", col_values)


@pytest.fixture  # continuous AB, 3 rows
def continuous() -> NumPy:
    data = array([[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]], dtype="float32")
    col_values = {"A": None, "B": None}
    return NumPy(data, "continuous", col_values)


# A copy shares the source's data array rather than duplicating it.
def test_copy_working_state_shares_data_array(categorical: NumPy) -> None:
    clone = categorical.copy_working_state()

    assert clone is not categorical
    assert clone.data is categorical.data


# A copy always starts at the full size of the shared data array.
def test_copy_working_state_starts_at_full_size(categorical: NumPy) -> None:
    source = categorical.copy_working_state()
    source.set_N(2)

    clone = source.copy_working_state()

    assert clone.N == 3
    assert clone.sample.shape[0] == 3


# A copy carries no value counts until it is sampled.
def test_copy_working_state_starts_without_value_counts(
    categorical: NumPy,
) -> None:
    clone = categorical.copy_working_state()

    assert clone.node_values == {}


# Sampling a copy leaves the source's working sample untouched.
def test_copy_working_state_samples_independently(categorical: NumPy) -> None:
    source = categorical.copy_working_state()
    clone = source.copy_working_state()

    clone.set_N(2)

    assert clone.N == 2
    assert source.N == 3
    assert source.sample.shape[0] == 3


# Sampling the source leaves an existing copy untouched.
def test_copy_working_state_isolated_from_source_sampling(
    categorical: NumPy,
) -> None:
    clone = categorical.copy_working_state()
    clone.set_N(3)

    categorical.set_N(2)

    assert clone.N == 3
    assert clone.sample.shape[0] == 3


# A copy of a narrowed source samples from the whole data array.
def test_copy_working_state_samples_from_whole_data(
    categorical: NumPy,
) -> None:
    source = categorical.copy_working_state()
    source.set_N(2)

    clone = source.copy_working_state()
    clone.set_N(3)

    assert clone.N == 3
    assert clone.sample.shape[0] == 3


# A copy counts the values of its own sample.
def test_copy_working_state_counts_its_own_sample(
    categorical: NumPy,
) -> None:
    source = categorical.copy_working_state()
    source.set_N(2)

    clone = source.copy_working_state()
    clone.set_N(3)

    assert clone.node_values == {"A": {"0": 2, "1": 1}, "B": {"0": 1, "1": 2}}
    assert source.node_values == {"A": {"0": 2, "1": 0}, "B": {"0": 1, "1": 1}}


# Randomising a copy's names leaves the source's name maps intact.
def test_copy_working_state_isolates_randomised_names(
    categorical: NumPy,
) -> None:
    source = categorical.copy_working_state()
    clone = source.copy_working_state()

    clone.randomise_names(4)

    assert clone.ext_to_orig != source.ext_to_orig
    assert source.ext_to_orig == {"A": "A", "B": "B"}
    assert source.orig_to_ext == {"A": "A", "B": "B"}


# Setting a copy's node order leaves the source's order intact.
def test_copy_working_state_isolates_order(categorical: NumPy) -> None:
    source = categorical.copy_working_state()
    clone = source.copy_working_state()

    clone.set_order(("B", "A"))

    assert clone.order == (1, 0)
    assert source.order == (0, 1)


# A copy of continuous data recasts its own sample.
def test_copy_working_state_isolates_continuous_sample(
    continuous: NumPy,
) -> None:
    source = continuous.copy_working_state()
    clone = source.copy_working_state()

    clone.set_N(2)

    assert clone.sample.shape[0] == 2
    assert source.sample.shape[0] == 3
    assert clone.sample.dtype == "float64"
