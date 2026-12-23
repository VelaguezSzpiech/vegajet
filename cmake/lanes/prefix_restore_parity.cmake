# SPDX-License-Identifier: AGPL-3.0-only
# Offline self-test of the live prefix-cache / MTP certification harness (mock server subprocess, CPU only):
# clean A/B/A + NVMe restart passes, a corrupted pool restore is named, a nondeterministic control stops the run,
# and every arena above 30.2 GiB per rank is refused.
find_package(Python3 REQUIRED COMPONENTS Interpreter)
add_test(NAME test_certify_mtp_and_caching_selftest COMMAND "${Python3_EXECUTABLE}" -B
    "${CMAKE_CURRENT_SOURCE_DIR}/tools/certify_mtp_and_caching.py" --self-test)
set_tests_properties(test_certify_mtp_and_caching_selftest PROPERTIES TIMEOUT 120)
