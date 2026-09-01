# TetrioParity.Vision

Dependency-free color recognition for TETR.IO NEXT slots. The runtime path does
not inspect tetromino outlines: it compares BGRA samples with a robust OKLab
profile learned from the active mino skin.

## Main API

```csharp
// Decode assets/skins/mino_skin.png to positive-stride BGRA32 in the caller.
var atlasFrame = new BgraFrame(atlasBytes, atlasWidth, atlasHeight, atlasStride);
var profile = MinoSkinProfileBuilder.Build(
    atlasFrame,
    MinoSkinLayout.StandardConnected1024);

var classifier = new ColorPieceClassifier(profile);
var captureFrame = new BgraFrame(captureBytes, width, height, stride);
var raw = classifier.ClassifyRoi(captureFrame, nextSlotRoi);

var stable = stabilizer.Update(raw, monotonicElapsed);
```

`ClassifyRoi` has an overload for caller-selected normalized points, and
`ClassifySamples` accepts absolute points. Normalized sampling absorbs capture
scale changes as long as the layout locator supplies the correct ROI.

For automatic ROI localization, `ClassifyPixel` is the exact palette test and
`ClassifyPixelFast` uses an RGB555 table (32,768 entries) with the same profile,
distance radius and confidence gate. Call `WarmPixelLookup` before capture to
keep the one-time table construction off the first frame.

`ImmediateMinoStabilizer` has no fixed debounce. A high-confidence color change
is emitted on its first frame; hysteresis is used only for ambiguous evidence.
`SevenBagSequenceConstraint` is optional and is intended for newly appended
queue items, not the held/played-piece order.

PNG decoding and screen capture stay in platform adapters so this project has no
native or NuGet dependencies.
