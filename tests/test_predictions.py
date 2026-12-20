from io import BytesIO

import numpy as np
import pytest

from car_price.predictions import distribution, read_prices


@pytest.mark.parametrize("text", [
    "", "price\n12", "predicted_price\n", "predicted_price\n-1",
    "predicted_price\ninvalid", "predicted_price\ninf", "predicted_price\nTrue",
])
def test_bad_csv(text):
    with pytest.raises(ValueError):
        read_prices(BytesIO(text.encode()))


def test_compare_files_of_different_sizes():
    base = read_prices(BytesIO(b"predicted_price\n10\n30"))
    new = read_prices(BytesIO(b"predicted_price\n10\n10\n10\n30"))
    table = distribution({"base": base, "new": new}, bins=2)
    np.testing.assert_allclose(table.start, [10, 20, 10, 20])
    np.testing.assert_allclose(table.share, [.5, .5, .75, .25])
    assert table["count"].sum() == 6


def test_constant_prices():
    prices = read_prices(BytesIO(b"predicted_price\n100\n100"))
    table = distribution({"base": prices, "new": prices}, bins=5)
    np.testing.assert_allclose(table.groupby("sample").share.sum(), [1, 1])
