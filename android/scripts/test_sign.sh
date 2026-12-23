#!/usr/bin/env bash
# sign.sh with keys made up here:  test_sign.sh A.apk B.apk OUTDIR
# Leaves a.apk and b.apk signed with one key and other.apk with another, for upgrade_test.py.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
a=$1 b=$2 out=$3
mkdir -p "$out"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

pass=$(head -c 18 /dev/urandom | base64)
make_key() {  # file alias
  P=$pass keytool -genkeypair -keystore "$1" -storetype PKCS12 -alias "$2" -keyalg RSA -keysize 2048 \
    -validity 100 -dname "CN=test" -storepass:env P 2> /dev/null
}
make_key "$work/good.p12" tennis
make_key "$work/alias.p12" somethingelse
good=$(base64 < "$work/good.p12")          # wrapped lines, as `base64` prints them

sign() {  # base64 password in out
  ANDROID_KEYSTORE_BASE64=$1 ANDROID_KEYSTORE_PASSWORD=$2 bash "$here/sign.sh" "$3" "$4" 2>&1 | tee -a "$work/log"
}
refuses() {  # name, words expected, base64, password
  if sign "$3" "$4" "$a" "$work/bad.apk" > "$work/said"; then echo "NOT REFUSED: $1"; exit 1; fi
  grep -q "::error" "$work/said" && grep -q "$2" "$work/said" || { echo "refused without saying why: $1"; cat "$work/said"; exit 1; }
  [ ! -e "$work/bad.apk" ] || { echo "left a file behind: $1"; exit 1; }
  echo "refused, as it should be: $1"
}

sign "$good" "$pass" "$a" "$out/a.apk"
sign "$good" "$pass" "$b" "$out/b.apk"
[ "$(cat "$out/a.apk.key-kind")" = lasting ]
sign "" "" "$b" "$out/other.apk" | tee "$work/said"
grep -q "::warning" "$work/said"
grep -q "TEMPORARY KEY" "$work/said"
[ "$(cat "$out/other.apk.key-kind")" = temporary ]

refuses "wrong password"          "does not open"     "$good" "not-the-password"
refuses "not base64"              "is not base64"     "@@@ $good" "$pass"
refuses "half the file"           "is missing"        "$(printf %s "$good" | head -c 1200)" "$pass"
refuses "no password"             "PASSWORD is not"   "$good" ""
refuses "password without a key"  "BASE64 is not"     "" "$pass"
refuses "another alias"           "no private key"    "$(base64 < "$work/alias.p12")" "$pass"

if grep -qF -e "$pass" -e "not-the-password" -e "$(printf %s "$good" | head -1)" "$work/log"; then echo "a secret was printed"; exit 1; fi
echo "sign.sh: all as expected"
