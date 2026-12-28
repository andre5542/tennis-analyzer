# Third-party work

## Adapted code

**SciPy** (https://scipy.org), BSD 3-Clause. These Kotlin files follow SciPy's
own algorithms closely enough to be adaptations of its source:

- `android/engine/src/main/kotlin/tennis/engine/dsp/ButterworthBandpass.kt`
  (`scipy.signal.butter`, `zpk2sos`)
- `android/engine/src/main/kotlin/tennis/engine/dsp/Biquad.kt` (`sosfilt`)
- `android/engine/src/main/kotlin/tennis/engine/dsp/FindPeaks.kt` (`find_peaks`)
- `android/engine/src/main/kotlin/tennis/engine/dsp/SavitzkyGolay.kt`
  (`savgol_filter`)

```
Copyright (c) 2001-2002 Enthought, Inc. 2003, SciPy Developers.
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions
are met:

1. Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above
   copyright notice, this list of conditions and the following
   disclaimer in the documentation and/or other materials provided
   with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived
   from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

**Sports2D and Pose2Sim** (https://github.com/davidpagnon/Sports2D,
https://github.com/perfanalytics/pose2sim), BSD 3-Clause, by David Pagnon and
contributors. No code of theirs is here. `tennis/stature.py` takes from them the
idea of turning pixels into metres with the player's height, added up along the
body's segments, and its one constant was measured on Pose2Sim's demo videos.

`android/gradlew`, `android/gradlew.bat` and `gradle-wrapper.jar` are Gradle's
wrapper, Apache License 2.0.

## Downloaded when you set up, not included here

- MediaPipe's pose landmarker and EfficientDet-Lite0 models, from Google's model
  store, Apache License 2.0.
- Python and Android libraries, listed in `requirements.txt` and in the Gradle
  files, each under its own licence.
- Demo clips from Pexels and Mixkit, through `samples.py`. Their licences allow
  use, not redistribution, so do not commit them.
