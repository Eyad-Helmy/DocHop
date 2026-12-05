from warehouse import archive_report, build_report, needs_restock


def test_restock_boundary():
    assert needs_restock(9, 5) is True
    assert needs_restock(10, 5) is False


def test_build_report():
    assert build_report(2, 4) == {"reorder": True}


def test_archive_report():
    assert archive_report() == {"archived": True}
