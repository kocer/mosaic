from mosaic.core import catalog


def test_lookup_variants():
    for q in ("M42", "m 42", "NGC 1976", "ngc1976", "NGC01976"):
        o = catalog.lookup(q)
        assert o is not None and o.name == "NGC1976" and o.messier == "M42", q
    assert abs(catalog.lookup("M42").ra - 83.82) < 0.01 and abs(catalog.lookup("M42").dec + 5.39) < 0.01
    assert catalog.lookup("M45").common == "Pleiades"
    assert catalog.lookup("andromeda galaxy").messier == "M31"
    assert catalog.lookup("IC 434") is not None
    assert catalog.lookup("nothing like this") is None


def test_search_ranks_messier_first():
    hits = catalog.search("orion")
    assert hits and hits[0].messier in ("M42", "M43")
    assert len(catalog.load()) > 13000
    assert sum(1 for o in catalog.load() if o.messier) >= 109
