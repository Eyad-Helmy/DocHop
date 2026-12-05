def units_left(on_hand, reserved):
    return max(0, on_hand - reserved)


def refresh():
    return "stock"
