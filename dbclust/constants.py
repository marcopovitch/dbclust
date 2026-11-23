"""Physical constants shared across DBClust."""

# Kilometers per degree of great-circle arc on a sphere of radius 6371 km
# (same value as obspy.geodetics.degrees2kilometers).
KM_PER_DEGREE = 111.195

# Stability given to a cluster whose stability is unknown (PyOcto cluster with
# no Leiden/HDBSCAN parent, desynchronised stability array, ...). Neither
# Leiden nor HDBSCAN stability is a probability: never default to 1.0, which
# would let the cluster bypass stability-based overrides.
ORPHAN_STABILITY = 0.0
