# SPDX-License-Identifier: AGPL-3.0-only
# Registry API for the single .hsaco registration manifest (cmake/hsaco_manifest.cmake).
#
# The manifest is plain CMake: each code object is one vj_hsaco_register(...) call, so quoting,
# comments, bracket arguments, variables and command case follow CMake itself. Registration has no
# side effects beyond recording the entry, which lets every consumer read the same list:
#   * CMakeLists.txt          native hipcc path: vj_add_hsaco() per entry (gated build targets)
#   * cmake/lanes/vj212.cmake upstream-clang path: one upstream_<name> target per entry
#
#   vj_hsaco_register(NAME <target-stem> SRC <repo-relative source> LANE <root|lane-file-stem>
#                     [WHEN_EXISTS <repo-relative file>...] [MISSING_MESSAGE <text>]
#                     [FLAGS <compiler flag>...])
#
#   LANE            provenance: `root` (formerly the top-level CMakeLists.txt) or the stem of an existing
#                   cmake/lanes/<stem>.cmake. Validated, so a renamed lane cannot leave a stale tag behind.
#   WHEN_EXISTS     the native consumer builds the entry only if every listed file exists (the optional
#                   kernel families of the VM). The upstream consumer only requires SRC to exist.
#   MISSING_MESSAGE native consumer: WARNING text when the entry is skipped for a missing WHEN_EXISTS file.
#   FLAGS           extra compiler flags, passed verbatim and in order (list elements, as before).
#
# Errors are CMake FATAL_ERRORs, so the offending manifest line is in the call stack: duplicate NAME,
# missing/empty NAME, SRC or LANE, keyword without value, unexpected (positional) arguments, a NAME that
# is not an identifier, an absolute or '..' SRC, an unknown LANE.
include_guard(GLOBAL)

set(VJ_HSACO_LANE_DIR "${CMAKE_CURRENT_LIST_DIR}/lanes")

set_property(GLOBAL PROPERTY VJ_HSACO_NAMES "")

function(vj_hsaco_register)
    cmake_parse_arguments(PARSE_ARGV 0 _r "" "NAME;SRC;LANE;MISSING_MESSAGE" "WHEN_EXISTS;FLAGS")
    if(_r_UNPARSED_ARGUMENTS)
        message(FATAL_ERROR "malformed vj_hsaco_register: unexpected argument(s) "
                            "'${_r_UNPARSED_ARGUMENTS}' (use NAME/SRC/LANE/WHEN_EXISTS/FLAGS keywords)")
    endif()
    foreach(_kw IN ITEMS NAME SRC LANE)
        if("${_r_${_kw}}" STREQUAL "" OR "${_kw}" IN_LIST _r_KEYWORDS_MISSING_VALUES)
            message(FATAL_ERROR "malformed vj_hsaco_register(${ARGV}): ${_kw} is missing or empty")
        endif()
    endforeach()
    if("MISSING_MESSAGE" IN_LIST _r_KEYWORDS_MISSING_VALUES)
        message(FATAL_ERROR "malformed vj_hsaco_register(NAME ${_r_NAME}): MISSING_MESSAGE has no text")
    endif()
    if(NOT _r_NAME MATCHES "^[A-Za-z_][A-Za-z0-9_]*$")
        message(FATAL_ERROR "vj_hsaco_register: NAME '${_r_NAME}' is not a valid identifier "
                            "(it becomes hsaco_<name>, <name>_hsaco and upstream_<name> targets)")
    endif()
    if(_r_SRC MATCHES "^/" OR _r_SRC MATCHES "(^|/)\\.\\.(/|$)" OR _r_SRC MATCHES "[ \t]")
        message(FATAL_ERROR "vj_hsaco_register(${_r_NAME}): SRC '${_r_SRC}' must be a relative path "
                            "inside the repository (no leading '/', no '..', no whitespace)")
    endif()
    foreach(_f IN LISTS _r_WHEN_EXISTS)
        if(_f MATCHES "^/" OR _f MATCHES "(^|/)\\.\\.(/|$)")
            message(FATAL_ERROR "vj_hsaco_register(${_r_NAME}): WHEN_EXISTS '${_f}' must be a relative path "
                                "inside the repository")
        endif()
    endforeach()
    if(NOT _r_LANE STREQUAL "root" AND NOT EXISTS "${VJ_HSACO_LANE_DIR}/${_r_LANE}.cmake")
        message(FATAL_ERROR "vj_hsaco_register(${_r_NAME}): unknown lane '${_r_LANE}' "
                            "(expected `root` or an existing cmake/lanes/<lane>.cmake)")
    endif()
    get_property(_names GLOBAL PROPERTY VJ_HSACO_NAMES)
    if(_r_NAME IN_LIST _names)
        get_property(_first GLOBAL PROPERTY VJ_HSACO_ENTRY_${_r_NAME}_ORIGIN)
        message(FATAL_ERROR "duplicate vj_hsaco_register for '${_r_NAME}' (first registered in ${_first}, "
                            "again in ${CMAKE_CURRENT_LIST_FILE})")
    endif()
    set_property(GLOBAL APPEND PROPERTY VJ_HSACO_NAMES "${_r_NAME}")
    set_property(GLOBAL PROPERTY VJ_HSACO_ENTRY_${_r_NAME}_ORIGIN "${CMAKE_CURRENT_LIST_FILE}")
    set_property(GLOBAL PROPERTY VJ_HSACO_ENTRY_${_r_NAME}_SRC "${_r_SRC}")
    set_property(GLOBAL PROPERTY VJ_HSACO_ENTRY_${_r_NAME}_LANE "${_r_LANE}")
    set_property(GLOBAL PROPERTY VJ_HSACO_ENTRY_${_r_NAME}_WHEN_EXISTS "${_r_WHEN_EXISTS}")
    set_property(GLOBAL PROPERTY VJ_HSACO_ENTRY_${_r_NAME}_MISSING_MESSAGE "${_r_MISSING_MESSAGE}")
    set_property(GLOBAL PROPERTY VJ_HSACO_ENTRY_${_r_NAME}_FLAGS "${_r_FLAGS}")
endfunction()

# vj_hsaco_names(<out-var>): registered names in registration order. Fails when nothing is registered, so a
# consumer can never silently build or enumerate an empty set.
function(vj_hsaco_names out)
    get_property(_names GLOBAL PROPERTY VJ_HSACO_NAMES)
    if(NOT _names)
        message(FATAL_ERROR "no .hsaco kernel is registered (cmake/hsaco_manifest.cmake was not included "
                            "or is empty)")
    endif()
    set(${out} "${_names}" PARENT_SCOPE)
endfunction()

# vj_hsaco_is_registered(<name> <out-var>)
function(vj_hsaco_is_registered name out)
    get_property(_names GLOBAL PROPERTY VJ_HSACO_NAMES)
    if(name IN_LIST _names)
        set(${out} TRUE PARENT_SCOPE)
    else()
        set(${out} FALSE PARENT_SCOPE)
    endif()
endfunction()

# vj_hsaco_load(<name> <prefix>): sets <prefix>_SRC, _LANE, _WHEN_EXISTS, _MISSING_MESSAGE, _FLAGS.
function(vj_hsaco_load name prefix)
    vj_hsaco_is_registered(${name} _known)
    if(NOT _known)
        message(FATAL_ERROR "vj_hsaco_load: '${name}' is not registered in cmake/hsaco_manifest.cmake")
    endif()
    foreach(_field IN ITEMS SRC LANE WHEN_EXISTS MISSING_MESSAGE FLAGS)
        get_property(_value GLOBAL PROPERTY VJ_HSACO_ENTRY_${name}_${_field})
        set(${prefix}_${_field} "${_value}" PARENT_SCOPE)
    endforeach()
endfunction()

# vj_hsaco_present(<name> <root> <out-var>): TRUE if every WHEN_EXISTS file of the entry exists under <root>.
function(vj_hsaco_present name root out)
    vj_hsaco_load(${name} _p)
    set(_ok TRUE)
    foreach(_f IN LISTS _p_WHEN_EXISTS)
        if(NOT EXISTS "${root}/${_f}")
            set(_ok FALSE)
        endif()
    endforeach()
    set(${out} ${_ok} PARENT_SCOPE)
endfunction()
