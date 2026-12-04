# Argument checking for the NumPy data adapter.
#
# The checks depend on their arguments alone, so they sit outside the class
# that builds the adapter's dataset objects. Each message names the entry
# point it guards and the tests assert that wording, so the text is fixed.

from pandas import DataFrame

from causaliq_data.data import DatasetType


def _check_read_args(
    filename: str, dstype: DatasetType, N: int | None
) -> None:
    """Check the argument types and values for ``NumPy.read``.

    Args:
        filename: Path to the data file to read.
        dstype: Requested dataset type.
        N: Number of rows to read, or None for every row.

    Raises:
        TypeError: If an argument has the wrong type.
        ValueError: If N is below two, which cannot describe a dataset.
    """
    if (
        not isinstance(filename, str)
        or (N is not None and (not isinstance(N, int) or isinstance(N, bool)))
        or (
            not isinstance(dstype, (DatasetType, str))
            or dstype not in {v for v in DatasetType}
        )
    ):
        raise TypeError("Bad argument types for data.read")
    if N is not None and N < 2:
        raise ValueError("Bad argument values for data.read")


def _check_from_df_args(
    df: DataFrame, dstype: DatasetType, keep_df: bool
) -> None:
    """Check the argument types and values for ``NumPy.from_df``.

    Args:
        df: Dataframe holding the data.
        dstype: Requested dataset type.
        keep_df: Whether the caller keeps, and so copies, the dataframe.

    Raises:
        TypeError: If an argument has the wrong type.
        ValueError: If the dataframe cannot describe a dataset of the
            requested type.
    """
    if (
        not isinstance(df, DataFrame)
        or not isinstance(keep_df, bool)
        or (
            not isinstance(dstype, (DatasetType, str))
            or dstype not in {v for v in DatasetType}
        )
    ):
        raise TypeError("NumPy.from_df() bad arg type")

    dtypes = {df[c].dtype.__str__() for c in df.columns}
    if (
        len(df.columns) == 1
        or len(df) == 1
        or (dstype == "categorical" and dtypes != {"category"})
        or (dstype == "continuous" and dtypes != {"float32"})
    ):
        raise ValueError("NumPy.from_df() bad arg value")


def _check_set_N_args(
    N: int,
    seed: int | None,
    random_selection: bool,
    n_rows: int,
) -> None:
    """Check the argument types and values for ``NumPy.set_N``.

    Args:
        N: Requested working sample size.
        seed: Row-order randomisation seed, or None for the stored order.
        random_selection: Whether the rows themselves are also sampled.
        n_rows: Number of rows available to sample from.

    Raises:
        TypeError: If an argument has the wrong type.
        ValueError: If N is outside the available rows, or the seed is
            outside the range 0 to 100.
    """
    if (
        not isinstance(N, int)
        or isinstance(N, bool)
        or not isinstance(random_selection, bool)
        or seed is not None
        and (not isinstance(seed, int) or isinstance(seed, bool))
    ):
        raise TypeError("NumPy.set_N() bad arg type")

    if N < 1 or N > n_rows or (seed is not None and (seed < 0 or seed > 100)):
        raise ValueError("NumPy.set_N() bad arg value")


def _check_numpy_marginals_args(
    node: str, parents: dict, values_reqd: bool
) -> None:
    """Check the argument types for ``NumPy.marginals``.

    Args:
        node: Node whose marginal is requested.
        parents: Mapping of node to its parent node names.
        values_reqd: Whether the marginal values are required.

    Raises:
        TypeError: If an argument has the wrong type.
    """
    if (
        not isinstance(node, str)
        or not isinstance(parents, dict)
        or not all([isinstance(p, list) for p in parents.values()])
        or not isinstance(values_reqd, bool)
    ):
        raise TypeError("NumPy.marginals() bad arg type")
