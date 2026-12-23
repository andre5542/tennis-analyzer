#!/usr/bin/env bash
# Sign a release APK:  sign.sh UNSIGNED.apk SIGNED.apk
#
# The key comes from the environment, where the workflow puts two GitHub secrets
# (android/SIGNING.md): ANDROID_KEYSTORE_BASE64 and ANDROID_KEYSTORE_PASSWORD.
#
# - Neither is set (a fork, a pull request): a key is made up for this one file,
#   and says so in its own name.
# - Both are set: that key, or a failure. Never the made-up one in its place,
#   because an app signed with it cannot be updated and nobody would notice.
#
# Signing is kept out of Gradle so that no plugin or dependency of the build ever
# runs beside the key.
set -euo pipefail
umask 077

ALIAS=tennis
TEMPORARY="TEMPORARY KEY, updates will not install"

die() { echo "::error title=The app was not signed::$1"; exit 1; }

in=$1 out=$2
b64=${ANDROID_KEYSTORE_BASE64:-}
export ANDROID_KEYSTORE_PASSWORD=${ANDROID_KEYSTORE_PASSWORD:-}
unset ANDROID_KEYSTORE_BASE64
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
key=$work/key.p12
rm -f "$out"

if [ -z "$b64" ] && [ -z "$ANDROID_KEYSTORE_PASSWORD" ]; then
  kind=temporary
  ANDROID_KEYSTORE_PASSWORD=$(head -c 24 /dev/urandom | base64)
  keytool -genkeypair -keystore "$key" -storetype PKCS12 -alias $ALIAS -keyalg RSA -keysize 2048 \
    -validity 10000 -dname "CN=${TEMPORARY/,/\\,}" -storepass:env ANDROID_KEYSTORE_PASSWORD 2> /dev/null
  echo "::warning title=Temporary key::No signing secrets here, so this build cannot be updated later."
else
  kind=lasting
  [ -n "$b64" ] || die "ANDROID_KEYSTORE_PASSWORD is set but ANDROID_KEYSTORE_BASE64 is not."
  [ -n "$ANDROID_KEYSTORE_PASSWORD" ] || die "ANDROID_KEYSTORE_BASE64 is set but ANDROID_KEYSTORE_PASSWORD is not."
  printf %s "$b64" | tr -d '[:space:]' | base64 -d > "$key" 2> /dev/null && [ -s "$key" ] \
    || die "ANDROID_KEYSTORE_BASE64 is not base64, or part of it is missing."
  # keytool's own words are not printed: only what is wrong, never what was tried.
  keytool -list -keystore "$key" -storepass:env ANDROID_KEYSTORE_PASSWORD > /dev/null 2>&1 \
    || die "The keystore does not open: ANDROID_KEYSTORE_PASSWORD is wrong, or ANDROID_KEYSTORE_BASE64 is not the whole file."
  keytool -list -keystore "$key" -storepass:env ANDROID_KEYSTORE_PASSWORD -alias $ALIAS 2> /dev/null | grep -q PrivateKeyEntry \
    || die "The keystore opens but holds no private key called '$ALIAS'."
fi

tools=$(ls -d "$ANDROID_HOME"/build-tools/*/ | sort -V | tail -1)
"$tools/zipalign" -f -P 16 4 "$in" "$work/aligned.apk"
"$tools/apksigner" sign --ks "$key" --ks-key-alias $ALIAS --ks-pass env:ANDROID_KEYSTORE_PASSWORD \
  --out "$work/signed.apk" "$work/aligned.apk" || die "apksigner refused the key."
# What it says here is public: every installed app carries it.
"$tools/apksigner" verify --print-certs "$work/signed.apk" | grep -E "certificate (DN|SHA-256)"
mv "$work/signed.apk" "$out"
echo "$kind" > "$out.key-kind"
echo "signed with a $kind key: $out"
