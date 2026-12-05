def apply_discount(price):
    return price * 0.9


def checkout(price):
    return apply_discount(price)


def archive_price(price):
    """Historical price calculation for archived orders."""
    return round(price, 2)
