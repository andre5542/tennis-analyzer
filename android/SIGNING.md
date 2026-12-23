# The signing key

Android installs a new version over the old one only when both are signed with
the same key. `android-release.yml` signs with the key in two GitHub secrets:

| Secret | What it holds |
|---|---|
| `ANDROID_KEYSTORE_BASE64` | the key file, as base64 text |
| `ANDROID_KEYSTORE_PASSWORD` | its password |

Without them (a fork, a pull request) the build is signed with a key made up on
the spot. Its artifact is called `tennis-app-TEMPORARY-KEY`, its version name
ends in `-temporary-key`, and no later version will install over it. With only
one of them, or a wrong one, the build fails and says which.

## Making it, once

On your own machine, outside this folder, and never here or in a chat. `keytool` comes with any JDK.

```bash
keytool -genkeypair -keystore ~/tennis-release.p12 -storetype PKCS12 -alias tennis \
  -keyalg RSA -keysize 4096 -validity 10000 -dname "CN=Tennis Analysis"
base64 ~/tennis-release.p12
```

The alias has to be `tennis`. The name after `CN=` can be read in every
installed app, so keep it free of anything personal. Put what `base64` prints
and the password in the two secrets (Settings, Secrets and variables, Actions).
Keep the file and the password somewhere safe: GitHub never shows a secret
again, and without the key every phone has to uninstall once more, which erases
its saved sessions.

A build is made by pushing a tag that starts with `app-`. The key is only ever
given to one job of that build, which runs
`scripts/sign.sh` and nothing from the build.

