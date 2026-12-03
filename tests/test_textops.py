from cirlens.analysis import textops


def test_swap_binds_attributes_to_objects():
    new, words = textops.swap_attributes("red shirt with a blue collar")
    assert new == "blue shirt with a red collar"
    assert words == ("red", "blue")


def test_swap_keeps_case():
    new, _ = textops.swap_attributes("Red shirt with a blue collar")
    assert new == "Blue shirt with a red collar"


def test_swap_skips_coordinated_words():
    # "black and white" describes one thing; swapping it changes nothing
    assert textops.swap_attributes("is black and white") is None
    assert textops.swap_attributes("a black/white dress") is None
    new, words = textops.swap_attributes("black and white top with a red skirt")
    assert words == ("black", "red") and new == "red and white top with a black skirt"


def test_swap_ignores_synonyms():
    assert textops.swap_attributes("grey shirt with gray buttons") is None


def test_replace_uses_a_contrasting_word():
    new, words = textops.replace_attribute("make the shirt red")
    assert words == ("red", "blue") and new == "make the shirt blue"
    # the contrast is skipped when it is already in the text
    new, words = textops.replace_attribute("red top and blue pants")
    assert words[0] == "red" and words[1] not in ("red", "blue")


def test_replace_without_attributes():
    assert textops.replace_attribute("show three dogs instead of one") is None


def test_shuffle_is_deterministic_and_changes_order():
    a = textops.shuffle_words("make the top block red", key="q1")
    b = textops.shuffle_words("make the top block red", key="q1")
    assert a == b and a != "make the top block red"
    assert sorted(a.split()) == sorted("make the top block red".split())
    assert textops.shuffle_words("red red", key="x") is None


def test_tags():
    t = textops.tags("Remove the two dogs on the left and make it red and blue")
    for tag in ("color", "multi_attribute", "count", "negation", "spatial", "add_remove", "len:long"):
        assert tag in t, tag
    assert "len:short" in textops.tags("more red")


def test_drop_each_word():
    assert textops.drop_each_word("a b c") == [("a", "b c"), ("b", "a c"), ("c", "a b")]
