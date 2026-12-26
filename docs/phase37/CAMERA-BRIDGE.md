# The camera bridge

A picture taken by a computer's camera is HOST-ASSISTED capture, not the phone's camera. It goes through the same page
and companion as the sound: [MICROPHONE-BRIDGE.md](MICROPHONE-BRIDGE.md) has how to start it, what it forwards, its
limits and what was tested.

## A picture

```text
camera -> preview -> Capture -> turn, crop -> Send -> at most 2 Mi pixels, RGB -> POST /api/picture -> POST /api/send?with=1
```

- The camera is chosen and started by the person. 1920 x 1080 is asked for; the camera may give another size.
- **Capture** takes one frame and stops the camera, unless "Keep the camera on" is ticked. **Retake** throws the frame
  away and starts the camera again.
- **Turn** by 90 degrees to the right; **crop** by dragging over the picture or by four percentages, which work with a
  keyboard. Turning clears the crop.
- **Nothing is sent until Send is pressed.** Then the cut part is made smaller if need be (never larger) to at most
  2 097 152 pixels, and its RGB bytes go up in pieces of 60 000, as the phone's own page does. The phone reads no JPEG
  or PNG.
- "Read the text", "Translate" and "Summarise" only fill in the question.
- The red lamp is read from the camera's tracks. Hiding or leaving the page stops them; the captured picture stays in
  the page until it is left.
- Upload and first word are timed as for sound; capture is the time to copy the frame.

Video is not sent: one still picture for one question. The model sees at most 256 tokens of it
(`docs/lfm3/REPORT.md`), so small print is easier to read after a crop.
