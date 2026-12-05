from stock import units_left


def needs_restock(on_hand, reserved):
    return units_left(on_hand, reserved) < 5


def build_report(on_hand, reserved):
    return {"reorder": needs_restock(on_hand, reserved)}


def archive_report():
    return {"archived": True}
