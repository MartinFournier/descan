import pytest

from descan.check import Crop, suspects


def crops(**sizes):
    return [Crop(name, *size) for name, size in sizes.items()]


USUAL = {f"p{n}": size for n, size in enumerate([(152, 102), (101, 150), (150, 103)])}


@pytest.mark.parametrize(
    "pair", [(152, 204), (212, 151), (152, 225), (102, 310), (302, 100)]
)
def test_two_prints_in_one_crop_are_listed(pair):
    ((name, why),) = suspects(crops(**USUAL, joined=pair))
    assert (name, "two" in why) == ("joined", True)


def test_usual_sizes_are_not_listed():
    assert suspects([]) == []
    assert suspects(crops(**USUAL)) == []
    # 13 x 18 is twice 9 x 13, but comes in numbers.
    small = {f"s{n}": (127, 89) for n in range(6)}
    assert suspects(crops(**small, a=(127, 178), b=(178, 127), c=(126, 177))) == []
    assert [name for name, _ in suspects(crops(**small, a=(127, 178)))] == ["a"]


def test_slivers_are_listed():
    ((name, _),) = suspects(crops(**USUAL, sliver=(150, 40)))
    assert name == "sliver"


def test_crops_at_the_edge_are_listed_unless_most_are():
    cut = Crop("cut", 150, 101, ("left", "top"))
    ((name, why),) = suspects([*crops(**USUAL), cut])
    assert name == "cut" and "left and top edge" in why
    against = [Crop(f"e{n}", 150, 101, ("top",)) for n in range(9)]
    ((name, why),) = suspects([*crops(**USUAL), *against])
    assert name == "9 crops" and "Fine if" in why
