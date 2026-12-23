#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

# Brings a host to oracle-ready: installs or updates every external tool the validators and the
# benchmark use, builds the source ones, and smoke-tests whatever changed. Safe to run again.
#
#   scripts/install_oracles.sh              converge: install, update, verify
#   scripts/install_oracles.sh --check      report versions and updates, change nothing
#   VERIFY=1 scripts/install_oracles.sh     smoke-test everything
#
# Environment: ORACLE_HOME (/opt/oracles), BIN_DIR (/usr/local/bin), TEMURIN_MAJOR (25; KnotJob
# needs Java 23 or later), PIP, PIP_INSTALL_FLAGS and PY (for a venv), INSTALL_SAGE (0: SageMath is
# a multi-GB apt tree), VERIFY (0).

set -euo pipefail

# C.UTF-8 always exists; without it apt's maintainer scripts warn on every package.
export LC_ALL=C.UTF-8 LANG=C.UTF-8

ORACLE_HOME="${ORACLE_HOME:-/opt/oracles}"
BIN_DIR="${BIN_DIR:-/usr/local/bin}"
TEMURIN_MAJOR="${TEMURIN_MAJOR:-25}"
PIP="${PIP:-pip}"
PIP_INSTALL_FLAGS="${PIP_INSTALL_FLAGS:---break-system-packages}"
PY="${PY:-python}"
INSTALL_SAGE="${INSTALL_SAGE:-0}"
DEBUG="${DEBUG:-}"          # non-empty: stream each source build live instead of hiding it in a log
VERIFY="${VERIFY:-}"        # non-empty: re-run every smoke even for oracles that were already current
CHECK_ONLY=0               # set by --check: report each oracle's version and update state, change nothing

KNOTJOB_URL="https://www.maths.dur.ac.uk/users/dirk.schuetz/KnotJob.zip"
JAVAKH_REPO="https://github.com/geometer/JavaKh-v2.git"
KHTPP_REPO="https://github.com/cbz20/khtpp.git"
KHOHO_REPO="https://github.com/AShumakovitch/KhoHo.git"
KNOTKIT_REPO="https://github.com/cseed/knotkit.git"
YUIHFK_REPO="https://github.com/taketo1024/yui-hfk.git"
YUI_REPO="https://github.com/taketo1024/yui.git"

# Right-handed trefoil.
TREFOIL_PD='PD[X[1,4,2,5],X[3,6,4,1],X[5,2,6,3]]'

SUDO=""
if [ "$(id -u)" -ne 0 ]; then
  SUDO="sudo"
fi

STATUS_KFH="not attempted";     VERSION_KFH="-"
STATUS_SNAPPY="not attempted";  VERSION_SNAPPY="-"
STATUS_REGINA="not attempted";  VERSION_REGINA="-"
STATUS_KHOCA="not attempted";   VERSION_KHOCA="-"
STATUS_KNOTJOB="not attempted"; VERSION_KNOTJOB="-"
STATUS_JAVAKH="not attempted";  VERSION_JAVAKH="-"
STATUS_KHTPP="not attempted";   VERSION_KHTPP="-"
STATUS_KNOTKIT="not attempted"; VERSION_KNOTKIT="-"
STATUS_KHOHO="not attempted";   VERSION_KHOHO="-"
STATUS_YUIHFK="not attempted";  VERSION_YUIHFK="-"
STATUS_YKH="not attempted";     VERSION_YKH="-"
STATUS_SAGE="not attempted";    VERSION_SAGE="-"

ACT_PIP=0; ACT_KNOTJOB=0; ACT_JAVAKH=0; ACT_KHTPP=0; ACT_KNOTKIT=0; ACT_KHOHO=0; ACT_YUIHFK=0; ACT_YKH=0
ACTED=0                    # any oracle installed/built/updated this run (drives the closing verdict)

log() { printf '\n== %s\n' "$*"; }
info() { printf '   %s\n' "$*"; }
die() { printf '\nFATAL: %s\n' "$*" >&2; exit 1; }

pip_version() {
  ${PY} - "$1" <<'PY' 2>/dev/null || echo absent
import sys
from importlib.metadata import version, PackageNotFoundError
try:
    print(version(sys.argv[1]))
except PackageNotFoundError:
    print("absent")
PY
}

git_version() {
  [ -d "$1/.git" ] || { echo absent; return; }
  ${SUDO} git -C "$1" rev-parse --short HEAD 2>/dev/null || echo absent
}

file_hash() {
  [ -f "$1" ] || { echo absent; return; }
  sha256sum "$1" 2>/dev/null | cut -c1-12
}

git_remote_current() {
  local dir="$1" localsha remotesha
  localsha="$(${SUDO} git -C "${dir}" rev-parse HEAD 2>/dev/null)" || return 1
  remotesha="$(${SUDO} git -C "${dir}" ls-remote origin HEAD 2>/dev/null | awk '{print $1}')" || return 0
  [ -n "${remotesha}" ] && [ "${localsha}" != "${remotesha}" ] && return 1
  return 0
}

want_smoke() {
  [ "$1" = "1" ] || [ -n "${VERIFY}" ]
}

quiet_build() {
  local desc="$1" cmd="$2" logpath
  if [ -n "${DEBUG}" ]; then
    eval "${cmd}"
    return
  fi
  logpath="$(mktemp)"
  if ! eval "${cmd}" >"${logpath}" 2>&1; then
    tail -n 40 "${logpath}" >&2
    die "${desc} failed -- full build log at ${logpath}."
  fi
  rm -f "${logpath}"
}

. /etc/os-release
OS_ID="${ID:-}"
OS_CODENAME="${VERSION_CODENAME:-}"
[ -n "${OS_CODENAME}" ] || die "cannot determine VERSION_CODENAME from /etc/os-release."

# An egress proxy marks a blocked domain with an x-deny-reason header.

probe() {
  local url="$1" headers
  headers="$(curl -sS -L --max-time 30 -o /dev/null -D - "$url" 2>/dev/null)" || return 2
  if printf '%s' "${headers}" | grep -qi 'x-deny-reason'; then
    printf '%s' "${headers}" | grep -i 'x-deny-reason' >&2
    return 1
  fi
  printf '%s' "${headers}" | grep -qiE '^HTTP/' || return 2
  return 0
}

preflight() {
  log "Reachability preflight"
  local base_apt
  case "${OS_ID}" in
    ubuntu) base_apt="http://archive.ubuntu.com/ubuntu/dists/${OS_CODENAME}/Release" ;;
    debian) base_apt="http://deb.debian.org/debian/dists/${OS_CODENAME}/Release" ;;
    *) die "unsupported base OS '${OS_ID}' (expected ubuntu or debian)." ;;
  esac
  local urls="
    ${base_apt}
    https://packages.adoptium.net/artifactory/api/gpg/key/public
    https://pypi.org/simple/snappy/
    https://files.pythonhosted.org/
    ${KNOTJOB_URL}
    https://github.com/geometer/JavaKh-v2
    https://codeload.github.com/cbz20/khtpp/tar.gz/refs/heads/main
    https://sh.rustup.rs
    https://static.rust-lang.org/dist/channel-rust-stable.toml
    https://index.crates.io/config.json
  "
  local blocked=0 url rc
  for url in ${urls}; do
    set +e
    probe "${url}"; rc=$?
    if [ "${rc}" -eq 2 ]; then sleep 2; probe "${url}"; rc=$?; fi   # one retry on transient
    set -e
    case "${rc}" in
      0) info "ok       ${url}" ;;
      1) info "BLOCKED  ${url}"; blocked=$((blocked + 1)) ;;
      2) info "NO HTTP  ${url}"; blocked=$((blocked + 1)) ;;
    esac
  done
  if [ "${blocked}" -ne 0 ]; then
    die "${blocked} domain(s) not reachable. Whitelist them and retry in a NEW conversation
      (an egress whitelist change only takes effect on a fresh sandbox)."
  fi
}

apt_setup() {
  log "apt: Adoptium repo + build dependencies (Temurin ${TEMURIN_MAJOR}, GMP, Eigen, PARI, bison/flex)"
  curl -fsSL https://packages.adoptium.net/artifactory/api/gpg/key/public \
    | gpg --dearmor | ${SUDO} tee /usr/share/keyrings/adoptium.gpg >/dev/null
  echo "deb [signed-by=/usr/share/keyrings/adoptium.gpg] https://packages.adoptium.net/artifactory/deb ${OS_CODENAME} main" \
    | ${SUDO} tee /etc/apt/sources.list.d/adoptium.list >/dev/null

  # Only the sources needed here, so an unrelated broken apt source cannot fail the refresh.
  local tmp_src copied=0 f
  tmp_src="$(mktemp -d)"
  for f in /etc/apt/sources.list \
           /etc/apt/sources.list.d/ubuntu.sources \
           /etc/apt/sources.list.d/debian.sources; do
    if [ -s "${f}" ]; then ${SUDO} cp "${f}" "${tmp_src}/"; copied=$((copied + 1)); fi
  done
  ${SUDO} cp /etc/apt/sources.list.d/adoptium.list "${tmp_src}/"
  [ "${copied}" -gt 0 ] || die "no base apt sources found to refresh (looked for sources.list, ubuntu.sources, debian.sources)."
  ${SUDO} apt-get update -qq \
    -o Dir::Etc::sourceparts="${tmp_src}" \
    -o Dir::Etc::sourcelist="/dev/null" \
    -o APT::Get::List-Cleanup="0"
  ${SUDO} rm -rf "${tmp_src}"

  local pkgs="ca-certificates curl gnupg unzip git build-essential bison flex \
    libgmp-dev libgmpxx4ldbl libeigen3-dev libpari-dev pari-gp temurin-${TEMURIN_MAJOR}-jdk"
  if [ "${INSTALL_SAGE}" = "1" ]; then
    # bookworm is oldstable, so check that the candidate exists.
    if ${SUDO} apt-cache policy sagemath 2>/dev/null | grep -q 'Candidate: [0-9]'; then
      pkgs="${pkgs} sagemath"
    else
      die "INSTALL_SAGE=1 but no 'sagemath' candidate in the apt sources for ${OS_CODENAME}."
    fi
  fi
  DEBIAN_FRONTEND=noninteractive ${SUDO} apt-get install -y -qq ${pkgs} >/dev/null
  command -v java >/dev/null || die "java not on PATH after install."
  command -v g++  >/dev/null || die "g++ not on PATH after install."
  command -v gp   >/dev/null || die "gp (PARI/GP) not on PATH after install."
  info "installed $(java -version 2>&1 | head -1)"
  detect_headers
}

detect_headers() {
  GMP_INC="$(dirname "$(dpkg -L libgmp-dev  | grep -m1 '/gmp\.h$')")"
  PARI_INC="$(dirname "$(dirname "$(dpkg -L libpari-dev | grep -m1 '/pari\.h$')")")"
  [ -d "${GMP_INC}" ]  || die "could not locate gmp.h include dir."
  [ -d "${PARI_INC}" ] || die "could not locate pari.h include dir."
  info "gmp include: ${GMP_INC}   pari include: ${PARI_INC}"
}

apt_ready() {
  command -v java >/dev/null && command -v g++ >/dev/null && command -v gp >/dev/null || return 1
  dpkg -s libgmp-dev  >/dev/null 2>&1 && dpkg -s libpari-dev >/dev/null 2>&1 || return 1
  if [ "${INSTALL_SAGE}" = "1" ]; then command -v sage >/dev/null || return 1; fi
  return 0
}

ensure_apt() {
  if apt_ready; then
    log "apt: toolchain already present -- skipping index refresh and install"
    detect_headers
  else
    apt_setup
  fi
}

install_pip_oracles() {
  log "pip oracles: snappy (pulls kfh), regina, khoca (+ py sympy) -- applying any updates"
  local before_kfh before_snappy before_regina before_khoca
  before_kfh="$(pip_version knot_floer_homology)"
  before_snappy="$(pip_version snappy)"
  before_regina="$(pip_version regina)"
  before_khoca="$(pip_version khoca)"
  ${PIP} install ${PIP_INSTALL_FLAGS} -q -U snappy
  ${PIP} install ${PIP_INSTALL_FLAGS} -q -U regina khoca py sympy
  VERSION_KFH="$(pip_version knot_floer_homology)"
  VERSION_SNAPPY="$(pip_version snappy)"
  VERSION_REGINA="$(pip_version regina)"
  VERSION_KHOCA="$(pip_version khoca)"
  for v in "${VERSION_KFH}" "${VERSION_SNAPPY}" "${VERSION_REGINA}" "${VERSION_KHOCA}"; do
    [ "${v}" = "absent" ] && die "pip oracle missing after install (kfh=${VERSION_KFH} snappy=${VERSION_SNAPPY} regina=${VERSION_REGINA} khoca=${VERSION_KHOCA})."
  done
  if [ "${before_kfh}:${before_snappy}:${before_regina}:${before_khoca}" \
     = "${VERSION_KFH}:${VERSION_SNAPPY}:${VERSION_REGINA}:${VERSION_KHOCA}" ] \
     && [ "${before_snappy}" != "absent" ]; then
    STATUS_KFH="up to date"; STATUS_SNAPPY="up to date"
    STATUS_REGINA="up to date"; STATUS_KHOCA="up to date"
  else
    STATUS_KFH="installed/updated"; STATUS_SNAPPY="installed/updated"
    STATUS_REGINA="installed/updated"; STATUS_KHOCA="installed/updated"
    ACT_PIP=1; ACTED=1
  fi
}

smoke_pip_oracles() {
  log "pip oracle smokes (kfh import, SnapPy fig-8 volume, regina Jones, khoca trefoil sl2)"
  ${PY} - <<'PY' || die "pip-oracle smoke FAILED."
import importlib
importlib.import_module("knot_floer_homology")
print("   kfh: import knot_floer_homology OK")
import snappy
v = snappy.Manifold("4_1").volume(); expected = 2.0298832128
assert abs(v - expected) < 1e-6, f"4_1 volume {v} != {expected}"
print(f"   snappy: 4_1 volume = {v} (PASS)")
import regina
j = str(regina.ExampleLink.trefoil().jones())
assert j == "-x^8 + x^6 + x^2", f"regina trefoil jones {j!r}"
print(f"   regina: trefoil jones = {j} (PASS)")
import khoca
raw = str(khoca.InteractiveCalculator(0, "0.0", 0)("braidaaa"))
for tok in ("[-3, 8", "[-2, 6", "[0, 2"):
    assert tok in raw, f"khoca trefoil sl2 missing {tok}: {raw[:120]}"
print("   khoca: trefoil sl2 reduced part = t^-3 q^8 + t^-2 q^6 + t^0 q^2 (PASS)")
PY
  STATUS_KFH="installed + smoke PASS (import, wired run)"
  STATUS_SNAPPY="installed + smoke PASS"
  STATUS_REGINA="installed + smoke PASS"
  STATUS_KHOCA="installed + smoke PASS"
}

install_knotjob() {
  log "KnotJob"
  local dir="${ORACLE_HOME}/knotjob"
  local jar="${dir}/KnotJob/KnotJob.jar"
  ${SUDO} mkdir -p "${dir}"
  # The jar has no version string, so its hash decides whether it changed.
  curl -fsSL -o /tmp/KnotJob.zip "${KNOTJOB_URL}"
  ${SUDO} unzip -o -q /tmp/KnotJob.zip 'KnotJob/KnotJob.jar' -d /tmp/knotjob-fetch
  local fetched="/tmp/knotjob-fetch/KnotJob/KnotJob.jar"
  [ -f "${fetched}" ] || die "KnotJob.jar not found in the downloaded archive."
  local new_hash old_hash
  new_hash="$(file_hash "${fetched}")"
  old_hash="$(file_hash "${jar}")"
  if [ "${new_hash}" != "${old_hash}" ] || [ ! -x "${BIN_DIR}/knotjob" ]; then
    ${SUDO} mkdir -p "${dir}/KnotJob"
    ${SUDO} cp "${fetched}" "${jar}"
    ${SUDO} tee "${BIN_DIR}/knotjob" >/dev/null <<EOF
#!/usr/bin/env bash
exec java -jar "${jar}" "\$@"
EOF
    ${SUDO} chmod +x "${BIN_DIR}/knotjob"
    STATUS_KNOTJOB="installed/updated"; ACT_KNOTJOB=1; ACTED=1
    info "jar installed (${new_hash})"
  else
    STATUS_KNOTJOB="up to date"
    info "jar ${new_hash} unchanged"
  fi
  rm -rf /tmp/knotjob-fetch /tmp/KnotJob.zip
  command -v knotjob >/dev/null || die "knotjob wrapper not on PATH (${BIN_DIR})."
  VERSION_KNOTJOB="sha256:${new_hash}"
  info "wrapper at ${BIN_DIR}/knotjob"
}

smoke_knotjob() {
  log "KnotJob smoke (trefoil s-invariant)"
  local work="/tmp/knotjob-smoke"
  rm -rf "${work}"; mkdir -p "${work}"
  printf '%s\n' "${TREFOIL_PD}" > "${work}/trefoil.txt"
  ( cd "${work}" && knotjob trefoil.txt -kb0 -s0 >/dev/null 2>&1 )
  local out="${work}/trefoil.txt_s0_kb0"
  [ -f "${out}" ] || die "KnotJob wrote no output file -- run path broken."
  if grep -qE 'S-Invariant mod 0 : -?2$' "${out}"; then
    info "s-invariant magnitude 2 (PASS)"
  else
    cat "${out}" >&2; die "KnotJob smoke FAILED: trefoil s-invariant not +/-2."
  fi
  STATUS_KNOTJOB="installed + smoke PASS"
}

clone_or_pull() {
  local repo="$1" dir="$2" before after
  SRC_CHANGED=0
  if [ -d "${dir}/.git" ]; then
    before="$(${SUDO} git -C "${dir}" rev-parse HEAD 2>/dev/null || echo none)"
    ${SUDO} git -C "${dir}" fetch --depth 1 origin --quiet
    ${SUDO} git -C "${dir}" reset --hard --quiet '@{upstream}'
    after="$(${SUDO} git -C "${dir}" rev-parse HEAD)"
    if [ "${before}" = "${after}" ]; then
      info "source at ${after} unchanged upstream"
    else
      info "source updated ${before} -> ${after}"; SRC_CHANGED=1
    fi
  else
    ${SUDO} git clone --depth 1 --quiet "${repo}" "${dir}"
    SRC_CHANGED=1
  fi
}

install_javakh() {
  log "JavaKh-v2"
  local dir="${ORACLE_HOME}/javakh"
  ${SUDO} mkdir -p "${ORACLE_HOME}"
  clone_or_pull "${JAVAKH_REPO}" "${dir}"          # sets SRC_CHANGED
  if [ "${SRC_CHANGED}" = "0" ] && [ -d "${dir}/build" ] && [ -x "${BIN_DIR}/javakh" ]; then
    STATUS_JAVAKH="up to date"
    info "up to date; skipping build"
  else
    quiet_build "JavaKh build" '( cd "${dir}" && ${SUDO} sh build.sh )'
    [ -d "${dir}/build" ] || die "JavaKh build produced no build/ dir."
    local cp="${dir}/build:${dir}/jars/log4j-1.2.12.jar:${dir}/jars/junit-4.12.jar:${dir}/jars/commons-logging-1.1.jar:${dir}/jars/commons-io-1.2.jar:${dir}/jars/commons-cli-1.0.jar"
    ${SUDO} tee "${BIN_DIR}/javakh" >/dev/null <<EOF
#!/usr/bin/env bash
exec java -cp "${cp}" org.katlas.JavaKh.JavaKh "\$@"
EOF
    ${SUDO} chmod +x "${BIN_DIR}/javakh"
    command -v javakh >/dev/null || die "javakh wrapper not on PATH (${BIN_DIR})."
    STATUS_JAVAKH="built/updated"; ACT_JAVAKH=1; ACTED=1
    info "wrapper at ${BIN_DIR}/javakh"
  fi
  VERSION_JAVAKH="git:$(git_version "${dir}")"
}

smoke_javakh() {
  log "JavaKh smoke (trefoil rational Khovanov, PD on stdin)"
  local out
  if ! out="$(printf '%s\n' "${TREFOIL_PD}" | timeout 60 javakh -Q 2>&1)"; then
    printf '%s\n' "${out}" >&2; die "JavaKh smoke: invocation failed (nonzero exit or timeout)."
  fi
  # The trefoil over Q has generators in three homological degrees.
  if printf '%s' "${out}" | grep -q 't\^-3' \
     && printf '%s' "${out}" | grep -q 't\^-2' \
     && printf '%s' "${out}" | grep -q 't\^0'; then
    info "rational Khovanov spans t^-3,t^-2,t^0 (PASS)"
  else
    printf '%s\n' "${out}" >&2; die "JavaKh smoke FAILED: trefoil Khovanov shape unexpected."
  fi
  STATUS_JAVAKH="built + smoke PASS"
}

install_khtpp() {
  log "kht++"
  local dir="${ORACLE_HOME}/khtpp"
  ${SUDO} mkdir -p "${ORACLE_HOME}"
  clone_or_pull "${KHTPP_REPO}" "${dir}"           # sets SRC_CHANGED
  if [ "${SRC_CHANGED}" = "0" ] && [ -x "${dir}/kht++" ] && [ -x "${BIN_DIR}/khtpp" ]; then
    STATUS_KHTPP="up to date"
    info "up to date; skipping build"
  else
    # g++ needs cstdint for int_fast64_t.
    local hdr="${dir}/sources/headers/Coefficients.h"
    [ -f "${hdr}" ] || die "kht++ Coefficients.h missing -- upstream layout changed."
    if ! grep -q '#include <cstdint>' "${hdr}"; then
      ${SUDO} sed -i 's|#include <vector>|#include <vector>\n#include <cstdint>|' "${hdr}"
    fi
    quiet_build "kht++ build" '( cd "${dir}" && ${SUDO} make -s PATH_EIGEN=/usr/include/eigen3 CXX=g++ )'
    [ -x "${dir}/kht++" ] || die "kht++ build produced no binary."
    # kht++ strips a leading slash from its input path, so callers pass a relative one.
    ${SUDO} tee "${BIN_DIR}/khtpp" >/dev/null <<EOF
#!/usr/bin/env bash
exec "${dir}/kht++" "\$@"
EOF
    ${SUDO} chmod +x "${BIN_DIR}/khtpp"
    command -v khtpp >/dev/null || die "khtpp wrapper not on PATH (${BIN_DIR})."
    STATUS_KHTPP="built/updated"; ACT_KHTPP=1; ACTED=1
    info "wrapper at ${BIN_DIR}/khtpp"
  fi
  VERSION_KHTPP="git:$(git_version "${dir}")"
}

smoke_khtpp() {
  log "kht++ smoke (shipped 3_1 trefoil example)"
  local dir="${ORACLE_HOME}/khtpp" out
  [ -f "${dir}/examples/tests/3_1.kht" ] || die "kht++ shipped example missing under ${dir}."
  if ! out="$( cd "${dir}" && timeout 60 khtpp examples/tests/3_1.kht 2>&1 )"; then
    printf '%s\n' "${out}" >&2; die "kht++ smoke: invocation failed (nonzero exit or timeout)."
  fi
  if printf '%s' "${out}" | grep -q "Computation for" \
     && ! printf '%s' "${out}" | grep -qi "cannot read"; then
    info "computed the shipped 3_1 example (PASS)"
  else
    printf '%s\n' "${out}" >&2; die "kht++ smoke FAILED on the shipped 3_1 example."
  fi
  STATUS_KHTPP="built + smoke PASS"
}

install_knotkit() {
  log "knotkit"
  local dir="${ORACLE_HOME}/knotkit"
  ${SUDO} mkdir -p "${ORACLE_HOME}"
  clone_or_pull "${KNOTKIT_REPO}" "${dir}"         # sets SRC_CHANGED
  if [ "${SRC_CHANGED}" = "0" ] && [ -x "${dir}/kk" ] && [ -x "${BIN_DIR}/kk" ]; then
    STATUS_KNOTKIT="up to date"
    info "up to date; skipping build"
  else
    # bison 3 makes a parser that does not fit knotkit's 2012 grammar. Restore the shipped one and
    # date it newer than its sources, so make does not regenerate it.
    quiet_build "knotkit build" \
      '( cd "${dir}"
         ${SUDO} git checkout -- .
         ${SUDO} find . -name \*.o -delete
         ${SUDO} touch knot_parser/knot_parser.cc knot_parser/knot_parser.hh knot_parser/knot_scanner.cc \
                       rd_parser/rd_parser.cc rd_parser/rd_parser.hh rd_parser/rd_scanner.cc
         ${SUDO} make -s CXX=g++ OPTFLAGS="-O2 -g -std=c++14" \
                      INCLUDES="-I. -I${GMP_INC}" LDFLAGS="" LIBS="-lgmp -lgmpxx -lz" kk )'
    [ -x "${dir}/kk" ] || die "knotkit build produced no kk binary."
    ${SUDO} tee "${BIN_DIR}/kk" >/dev/null <<EOF
#!/usr/bin/env bash
exec "${dir}/kk" "\$@"
EOF
    ${SUDO} chmod +x "${BIN_DIR}/kk"
    command -v kk >/dev/null || die "kk wrapper not on PATH (${BIN_DIR})."
    STATUS_KNOTKIT="built/updated"; ACT_KNOTKIT=1; ACTED=1
    info "wrapper at ${BIN_DIR}/kk"
  fi
  VERSION_KNOTKIT="git:$(git_version "${dir}")"
}

smoke_knotkit() {
  log "knotkit smoke (trefoil Rasmussen s)"
  local out
  if ! out="$(timeout 60 kk s "T(2,3)" 2>&1)"; then
    printf '%s\n' "${out}" >&2; die "knotkit smoke: invocation failed (nonzero exit or timeout)."
  fi
  if printf '%s' "${out}" | grep -qE 's\(T\(2,3\).*= *-?2$'; then
    info "s(T(2,3)) magnitude 2 (PASS)"
  else
    printf '%s\n' "${out}" >&2; die "knotkit smoke FAILED: trefoil s not +/-2."
  fi
  STATUS_KNOTKIT="built + smoke PASS"
}

install_khoho() {
  log "KhoHo"
  local dir="${ORACLE_HOME}/khoho"
  ${SUDO} mkdir -p "${ORACLE_HOME}"
  clone_or_pull "${KHOHO_REPO}" "${dir}"           # sets SRC_CHANGED
  if [ "${SRC_CHANGED}" = "0" ] && ${SUDO} test -f "${dir}/print_ranks.so" && [ -x "${BIN_DIR}/khoho" ]; then
    STATUS_KHOHO="up to date"
    info "up to date; skipping build"
  else
    quiet_build "KhoHo build" '( cd "${dir}" && ${SUDO} make -s PARI_INPUT="-I${PARI_INC}" )'
    ${SUDO} test -f "${dir}/print_ranks.so" || die "KhoHo build produced no print_ranks.so."

    # KhoHo_gvars calls reset_all() while loading, before the main file defines MAX_DIAGRAM_NUM.
    # A pre-seeded DStore skips that call; reset_all() runs once every module is read. gp runs from
    # this directory because the install() paths are relative.
    ${SUDO} tee "${dir}/preamble.gp" >/dev/null <<'GP'
allocatemem(512*10^6);
DStore = vector(1);
read("KhoHo_gvars");
read("KhoHo_data");
read("KhoHo_diagr");
read("KhoHo_chain");
read("KhoHo_reduce");
read("KhoHo_print");
read("KhoHo");
reset_all();
GP

    ${SUDO} tee "${BIN_DIR}/khoho" >/dev/null <<EOF
#!/usr/bin/env bash
# khoho: run PARI/GP with KhoHo preloaded. Reads a gp program on stdin, appends quit.
set -euo pipefail
cd "${dir}"
tmp="\$(mktemp)"
{ cat "${dir}/preamble.gp"; cat; printf '\nquit;\n'; } > "\${tmp}"
gp -q "\${tmp}" </dev/null
rc=\$?
rm -f "\${tmp}"
exit \${rc}
EOF
    ${SUDO} chmod +x "${BIN_DIR}/khoho"
    command -v khoho >/dev/null || die "khoho wrapper not on PATH (${BIN_DIR})."
    STATUS_KHOHO="built/updated"; ACT_KHOHO=1; ACTED=1
    info "wrapper at ${BIN_DIR}/khoho"
  fi
  VERSION_KHOHO="git:$(git_version "${dir}")"
}

smoke_khoho() {
  log "KhoHo smoke (trefoil rational Khovanov polynomial)"
  local out
  if ! out="$(printf 'print(KhPol_Q(torus(2,3)));\n' | timeout 90 khoho 2>&1)"; then
    printf '%s\n' "${out}" >&2; die "KhoHo smoke: invocation failed (nonzero exit or timeout)."
  fi
  if printf '%s' "${out}" | grep -q 'q\^9\*t\^3'; then
    info "KhPol_Q(trefoil) includes q^9*t^3 (PASS)"
  else
    printf '%s\n' "${out}" >&2; die "KhoHo smoke FAILED: trefoil KhPol_Q unexpected."
  fi
  STATUS_KHOHO="built + smoke PASS"
}

install_rust() {
  log "Rust toolchain (rustup) for the cargo oracles"
  # Edition 2024 and the yui crates need rustc >= 1.89, newer than any apt cargo, so rustup owns
  # the toolchain. It lives under ORACLE_HOME, not a user's home, so a fresh box is reproducible.
  export RUSTUP_HOME="${RUSTUP_HOME:-${ORACLE_HOME}/rustup}"
  export CARGO_HOME="${CARGO_HOME:-${ORACLE_HOME}/cargo}"
  CARGO="${CARGO_HOME}/bin/cargo"
  RUST_CHANGED=0
  ${SUDO} mkdir -p "${ORACLE_HOME}"
  if [ ! -x "${CARGO}" ]; then
    curl --proto '=https' --tlsv1.2 -fsSL https://sh.rustup.rs \
      | ${SUDO} env RUSTUP_HOME="${RUSTUP_HOME}" CARGO_HOME="${CARGO_HOME}" sh -s -- \
          -y --no-modify-path --profile minimal --default-toolchain stable >/dev/null
    RUST_CHANGED=1
    info "rustup installed into ${CARGO_HOME}"
  else
    local before after
    before="$(${SUDO} env RUSTUP_HOME="${RUSTUP_HOME}" "${CARGO_HOME}/bin/rustc" --version 2>/dev/null || echo none)"
    ${SUDO} env RUSTUP_HOME="${RUSTUP_HOME}" CARGO_HOME="${CARGO_HOME}" "${CARGO_HOME}/bin/rustup" update stable >/dev/null 2>&1 || true
    after="$(${SUDO} env RUSTUP_HOME="${RUSTUP_HOME}" "${CARGO_HOME}/bin/rustc" --version 2>/dev/null || echo none)"
    [ "${before}" != "${after}" ] && RUST_CHANGED=1
  fi
  [ -x "${CARGO}" ] || die "cargo not present after rustup install."
  RUSTC_VERSION="$(${SUDO} env RUSTUP_HOME="${RUSTUP_HOME}" "${CARGO_HOME}/bin/rustc" --version 2>/dev/null | awk '{print $2}')"
  info "rustc ${RUSTC_VERSION}"
}

install_yuihfk() {
  log "yui-hfk (yhf: tau, Upsilon, surgery d-invariants)"
  local dir="${ORACLE_HOME}/yui-hfk"
  ${SUDO} mkdir -p "${ORACLE_HOME}"
  clone_or_pull "${YUIHFK_REPO}" "${dir}"          # sets SRC_CHANGED
  if [ "${SRC_CHANGED}" = "0" ] && [ "${RUST_CHANGED}" = "0" ] \
     && [ -x "${dir}/target/release/yhf" ] && [ -x "${BIN_DIR}/yhf" ]; then
    STATUS_YUIHFK="up to date"
    info "up to date; skipping build"
  else
    quiet_build "yui-hfk build" \
      '( cd "${dir}" && ${SUDO} env RUSTUP_HOME="${RUSTUP_HOME}" CARGO_HOME="${CARGO_HOME}" "${CARGO}" build --release )'
    [ -x "${dir}/target/release/yhf" ] || die "yui-hfk build produced no yhf binary."
    ${SUDO} tee "${BIN_DIR}/yhf" >/dev/null <<EOF
#!/usr/bin/env bash
exec "${dir}/target/release/yhf" "\$@"
EOF
    ${SUDO} chmod +x "${BIN_DIR}/yhf"
    command -v yhf >/dev/null || die "yhf wrapper not on PATH (${BIN_DIR})."
    STATUS_YUIHFK="built/updated"; ACT_YUIHFK=1; ACTED=1
    info "wrapper at ${BIN_DIR}/yhf"
  fi
  VERSION_YUIHFK="git:$(git_version "${dir}") rustc:${RUSTC_VERSION}"
}

smoke_yuihfk() {
  log "yui-hfk smoke (trefoil tau from a native 5x5 grid)"
  local data out
  data="$(mktemp -d)"
  mkdir -p "${data}/grid_diagrams"
  # Right-handed trefoil as [O, X] on a 5x5 grid; tau = 1.
  printf '%s\n' '[[2,1,0,4,3],[4,3,2,1,0]]' > "${data}/grid_diagrams/trefoil.json"
  if ! out="$(YUI_DATA_DIR="${data}" timeout 120 yhf tau trefoil 2>&1)"; then
    printf '%s\n' "${out}" >&2; rm -rf "${data}"; die "yui-hfk smoke: invocation failed."
  fi
  rm -rf "${data}"
  if printf '%s' "${out}" | grep -qx '1'; then
    info "tau(trefoil) = 1 (PASS)"
  else
    printf '%s\n' "${out}" >&2; die "yui-hfk smoke FAILED: tau(trefoil) != 1 (got: ${out})."
  fi
  STATUS_YUIHFK="built + smoke PASS"
}

install_ykh() {
  log "ykh (yui: Khovanov homology over Q and F2, reduced and unreduced)"
  local dir="${ORACLE_HOME}/yui"
  ${SUDO} mkdir -p "${ORACLE_HOME}"
  clone_or_pull "${YUI_REPO}" "${dir}"             # sets SRC_CHANGED
  if [ "${SRC_CHANGED}" = "0" ] && [ "${RUST_CHANGED}" = "0" ]      && [ -x "${dir}/target/release/ykh" ] && [ -x "${BIN_DIR}/ykh" ]; then
    STATUS_YKH="up to date"
    info "up to date; skipping build"
  else
    quiet_build "ykh build"       '( cd "${dir}" && ${SUDO} env RUSTUP_HOME="${RUSTUP_HOME}" CARGO_HOME="${CARGO_HOME}" "${CARGO}" build --release -p ykh )'
    [ -x "${dir}/target/release/ykh" ] || die "ykh build produced no ykh binary."
    ${SUDO} tee "${BIN_DIR}/ykh" >/dev/null <<EOF
#!/usr/bin/env bash
exec "${dir}/target/release/ykh" "\$@"
EOF
    ${SUDO} chmod +x "${BIN_DIR}/ykh"
    command -v ykh >/dev/null || die "ykh wrapper not on PATH (${BIN_DIR})."
    STATUS_YKH="built/updated"; ACT_YKH=1; ACTED=1
    info "wrapper at ${BIN_DIR}/ykh"
  fi
  VERSION_YKH="git:$(git_version "${dir}") rustc:${RUSTC_VERSION}"
}

smoke_ykh() {
  log "ykh smoke (trefoil rational Khovanov from its PD)"
  local out count
  # Right-handed trefoil PD; its rational Khovanov homology has four generators.
  if ! out="$(timeout 120 ykh kh -t Q '[[1,4,2,5],[3,6,4,1],[5,2,6,3]]' 2>&1)"; then
    printf '%s
' "${out}" >&2; die "ykh smoke: invocation failed."
  fi
  count="$(printf '%s' "${out}" | grep -o 'Q' | wc -l | tr -d ' ')"
  if [ "${count}" = "4" ]; then
    info "rational Khovanov of the trefoil has 4 generators (PASS)"
  else
    printf '%s
' "${out}" >&2; die "ykh smoke FAILED: trefoil Q-Khovanov rank ${count}, not 4."
  fi
  STATUS_YKH="built + smoke PASS"
}

check_sage() {
  if [ "${INSTALL_SAGE}" = "1" ]; then
    log "SageMath smoke"
    sage --version 2>/dev/null | grep -qi "SageMath" || die "sage --version did not report SageMath."
    info "$(sage --version 2>/dev/null | head -1)"
    STATUS_SAGE="installed + smoke PASS"
    VERSION_SAGE="$(sage --version 2>/dev/null | head -1 | sed 's/^SageMath version //; s/,.*//')"
  else
    log "SageMath (skipped)"
    info "INSTALL_SAGE=0: Sage is a CT 250 install (multi-GB apt tree); the sandbox reports it absent."
    STATUS_SAGE="skipped (CT 250 only; set INSTALL_SAGE=1)"
  fi
}

summary() {
  log "Summary"
  printf '   %-9s %-30s %s\n' "oracle" "version" "state"
  printf '   %-9s %-30s %s\n' "kfh"     "${VERSION_KFH}"     "${STATUS_KFH}"
  printf '   %-9s %-30s %s\n' "snappy"  "${VERSION_SNAPPY}"  "${STATUS_SNAPPY}"
  printf '   %-9s %-30s %s\n' "regina"  "${VERSION_REGINA}"  "${STATUS_REGINA}"
  printf '   %-9s %-30s %s\n' "khoca"   "${VERSION_KHOCA}"   "${STATUS_KHOCA}"
  printf '   %-9s %-30s %s\n' "knotjob" "${VERSION_KNOTJOB}" "${STATUS_KNOTJOB}"
  printf '   %-9s %-30s %s\n' "javakh"  "${VERSION_JAVAKH}"  "${STATUS_JAVAKH}"
  printf '   %-9s %-30s %s\n' "khtpp"   "${VERSION_KHTPP}"   "${STATUS_KHTPP}"
  printf '   %-9s %-30s %s\n' "knotkit" "${VERSION_KNOTKIT}" "${STATUS_KNOTKIT}"
  printf '   %-9s %-30s %s\n' "khoho"   "${VERSION_KHOHO}"   "${STATUS_KHOHO}"
  printf '   %-9s %-30s %s\n' "yui-hfk" "${VERSION_YUIHFK}"  "${STATUS_YUIHFK}"
  printf '   %-9s %-30s %s\n' "sage"    "${VERSION_SAGE}"    "${STATUS_SAGE}"
  printf '\n   ORACLE_HOME=%s   BIN_DIR=%s\n' "${ORACLE_HOME}" "${BIN_DIR}"
  info "Verify what the adapter sees:  PYTHONPATH=. ${PY} -c \"from scripts.comparison import adapters; [print(o.key, o.available()) for o in adapters.ORACLES]\""
}

check_source() {
  local key="$1" dir="$2" artifact="$3" bin="$4" sha state
  if [ ! -e "${artifact}" ] || [ ! -x "${bin}" ]; then
    printf '   %-9s %-22s %s\n' "${key}" "-" "MISSING"
    return 1
  fi
  sha="$(git_version "${dir}")"
  if git_remote_current "${dir}"; then state="current"; else state="update available"; fi
  printf '   %-9s %-22s %s\n' "${key}" "git:${sha}" "present (${state})"
  return 0
}

check_mode() {
  log "Oracle check (dry run -- nothing is installed, built, or modified)"
  printf '   %-9s %-22s %s\n' "oracle" "version" "state"
  local missing=0 pair key dist v
  for pair in "kfh:knot_floer_homology" "snappy:snappy" "regina:regina" "khoca:khoca"; do
    key="${pair%%:*}"; dist="${pair#*:}"
    v="$(pip_version "${dist}")"
    if [ "${v}" = "absent" ]; then
      printf '   %-9s %-22s %s\n' "${key}" "-" "MISSING"; missing=$((missing + 1))
    else
      printf '   %-9s %-22s %s\n' "${key}" "${v}" "present"
    fi
  done
  v="$(file_hash "${ORACLE_HOME}/knotjob/KnotJob/KnotJob.jar")"
  if [ "${v}" = "absent" ] || [ ! -x "${BIN_DIR}/knotjob" ]; then
    printf '   %-9s %-22s %s\n' "knotjob" "-" "MISSING"; missing=$((missing + 1))
  else
    printf '   %-9s %-22s %s\n' "knotjob" "sha256:${v}" "present"
  fi
  check_source javakh  "${ORACLE_HOME}/javakh"  "${ORACLE_HOME}/javakh/build"          "${BIN_DIR}/javakh" || missing=$((missing + 1))
  check_source khtpp   "${ORACLE_HOME}/khtpp"   "${ORACLE_HOME}/khtpp/kht++"           "${BIN_DIR}/khtpp"  || missing=$((missing + 1))
  check_source knotkit "${ORACLE_HOME}/knotkit" "${ORACLE_HOME}/knotkit/kk"            "${BIN_DIR}/kk"     || missing=$((missing + 1))
  check_source khoho   "${ORACLE_HOME}/khoho"   "${ORACLE_HOME}/khoho/print_ranks.so"  "${BIN_DIR}/khoho"  || missing=$((missing + 1))
  check_source yui-hfk "${ORACLE_HOME}/yui-hfk" "${ORACLE_HOME}/yui-hfk/target/release/yhf" "${BIN_DIR}/yhf" || missing=$((missing + 1))
  if command -v sage >/dev/null 2>&1; then
    printf '   %-9s %-22s %s\n' "sage" "$(sage --version 2>/dev/null | head -1 | sed 's/^SageMath version //; s/,.*//')" "present"
  else
    printf '   %-9s %-22s %s\n' "sage" "-" "absent (CT 250 only unless INSTALL_SAGE=1)"
  fi
  printf '\n'
  if [ "${missing}" -ne 0 ]; then
    info "${missing} oracle(s) missing -- run 'scripts/install_oracles.sh' (no --check) to converge."
    return 1
  fi
  info "All oracles present -- good to proceed. Run without --check to apply any upstream updates."
  return 0
}

verdict() {
  if [ "${ACTED}" -eq 0 ]; then
    log "All oracles present and current -- good to proceed."
  else
    log "Oracle setup complete (changes applied this run) -- good to proceed."
  fi
}

main() {
  for arg in "$@"; do
    case "${arg}" in
      --check) CHECK_ONLY=1 ;;
      *) die "unknown argument '${arg}' (accepted: --check)." ;;
    esac
  done
  if [ "${CHECK_ONLY}" -eq 1 ]; then
    check_mode; exit $?
  fi

  preflight
  ensure_apt              # installs the toolchain, or skips (no network) when already present
  install_pip_oracles     # applies updates; sets ACT_PIP if a version changed
  install_knotjob         # swaps the rolling jar only if its hash changed
  install_javakh          # each source oracle rebuilds only on an upstream change or missing artifact
  install_khtpp
  install_knotkit
  install_khoho
  install_rust            # rustup toolchain for the cargo oracles (sets RUST_CHANGED)
  install_yuihfk          # rebuilds on an upstream or toolchain change, or a missing binary
  install_ykh             # yui Khovanov CLI; same toolchain, built from the yui workspace

  want_smoke "${ACT_PIP}"     && smoke_pip_oracles || info "pip oracles unchanged; smoke skipped (VERIFY=1 to force)"
  want_smoke "${ACT_KNOTJOB}" && smoke_knotjob     || info "knotjob unchanged; smoke skipped (VERIFY=1 to force)"
  want_smoke "${ACT_JAVAKH}"  && smoke_javakh      || info "javakh unchanged; smoke skipped (VERIFY=1 to force)"
  want_smoke "${ACT_KHTPP}"   && smoke_khtpp       || info "khtpp unchanged; smoke skipped (VERIFY=1 to force)"
  want_smoke "${ACT_KNOTKIT}" && smoke_knotkit     || info "knotkit unchanged; smoke skipped (VERIFY=1 to force)"
  want_smoke "${ACT_KHOHO}"   && smoke_khoho       || info "khoho unchanged; smoke skipped (VERIFY=1 to force)"
  want_smoke "${ACT_YUIHFK}"  && smoke_yuihfk      || info "yui-hfk unchanged; smoke skipped (VERIFY=1 to force)"
  want_smoke "${ACT_YKH}"     && smoke_ykh         || info "ykh unchanged; smoke skipped (VERIFY=1 to force)"
  check_sage
  summary
  verdict
}

main "$@"
