# SPDX-License-Identifier: AGPL-3.0-only
# Called only after *all* per-object gates have succeeded. Never derive a
# release manifest by hashing whatever files happen to be in the output dir.
file(SHA256 "${OBJECT}" digest)
file(SIZE "${OBJECT}" bytes)
get_filename_component(name "${OBJECT}" NAME)
file(WRITE "${RECEIPT}.tmp" "${digest} ${bytes} ${name}\n")
file(RENAME "${RECEIPT}.tmp" "${RECEIPT}")
