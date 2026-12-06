from experiments import registry

KEYS = ["naive", "sdpa_flash", "sdpa_efficient", "sdpa_math", "triton"]


def test_every_key_accounted_for():
    assert [k for k, _, _ in registry.SPECS] == KEYS
    assert set(registry.IMPLS) | set(registry.IMPORT_ERRORS) == set(KEYS)
    assert not set(registry.IMPLS) & set(registry.IMPORT_ERRORS)


def test_impls_in_table_order():
    assert list(registry.IMPLS) == [k for k in KEYS if k in registry.IMPLS]


def test_import_errors_are_one_line_strings():
    for reason in registry.IMPORT_ERRORS.values():
        assert isinstance(reason, str) and reason and "\n" not in reason and len(reason) <= 200


def test_missing_module_lands_in_errors():
    impls, errors = registry.load([("x", "experiments.does_not_exist", "attention")])
    assert impls == {}
    assert "ModuleNotFoundError" in errors["x"] and "\n" not in errors["x"]


def test_missing_function_lands_in_errors():
    impls, errors = registry.load([("y", "experiments.common", "nope")])
    assert impls == {}
    assert errors["y"].startswith("AttributeError")
