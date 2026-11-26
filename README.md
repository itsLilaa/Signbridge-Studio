# Signbridge Studio

AI-powered English-to-American Sign Language translation.

## Live Application

https://signbridge-studio-production.up.railway.app

## Overview

Signbridge Studio is an accessibility research prototype
designed to help bridge communication barriers between
English speakers and American Sign Language users.

## Features

- English text-to-ASL translation
- Voice recognition using Faster Whisper
- AI-powered ASL gloss generation
- Dictionary-based sign animation
- Custom illustrated female avatar
- Animated hands and individual fingers
- Adjustable playback speed
- Downloadable MP4 animations
- Public cloud-hosted application
- Persistent usage limits

## System Architecture

English text or speech
    -> Speech recognition
    -> AI-powered ASL gloss generation
    -> Sign motion retrieval
    -> Animation rendering
    -> Video output

## Technologies

- Python
- FastAPI
- OpenAI API
- Faster Whisper
- OpenCV
- NumPy
- SciPy
- FFmpeg
- SQLite
- HTML, CSS, JavaScript
- Docker
- Railway

## Limitations

This application is an experimental educational prototype.
ASL translation accuracy requires independent validation
by fluent ASL signers.

Facial expressions, continuous signing and missing
hand-tracking data remain areas for future development.

This application is not a replacement for a qualified
sign language interpreter.

## Acknowledgements

The animation engine builds upon Andrea Unali's
open-source SignBridge project:
https://github.com/AndreaUnali/SignBridge

Motion data is derived from the WLASL dataset:
https://dxli94.github.io/WLASL/

Pretrained AI models and AI-assisted development
were used in creating this application.

API credentials and restricted motion data are excluded
from this repository. Running the full application
requires separately obtained motion data and API setup.

## Competition

World Artificial Intelligence Competition for Youth
(WAICY) 2026.
