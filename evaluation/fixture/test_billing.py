from billing import archive_price, checkout


class TestCheckout:
    def test_discount(self):
        assert checkout(100) == 90


def test_archive():
    assert archive_price(2.567) == 2.57
