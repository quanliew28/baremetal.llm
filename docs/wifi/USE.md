# Using Wi-Fi on the phone

2026-12-25. On the phone it has joined one WPA2 network and downloaded models over it
([`PHONE.md`](PHONE.md)). The image must be built with the Wi-Fi firmware from your own phone (`alioth-wifi-fw`), which is not in
this repository; without it the page says "This image has no Wi-Fi radio or firmware."

## Turning on and joining

1. Boot with `bmllm.wifi=on` (and, if you like, `bmllm.wifi_country=DE` with your country's two letters). Without the first word
   there is no Wi-Fi page and the radio is not touched. The radio is off at every start.
2. Open **System**, then the **Wi-Fi** tab, and tap **Turn on**. If no country was preset you are asked for it, once after each
   start; it is kept in memory only. Starting takes about 1.5 s; the screen says so first.
3. Tap a network. For a protected one, type the password on the on-screen keyboard (it shows as stars; **Show** reveals it) and
   tap **Join** or ENTER. An open network asks for a second tap.
4. When it says "Connected to ...", the line below gives the phone's address once the router has given one.
5. **Leave** leaves the network; **Turn off** turns the radio off. While the radio is on, `WIFI` is shown at the top right of
   every screen.

Drag the list to see more networks. Networks that hide their name are not listed and cannot be joined. Networks that want a user
name, or use WEP, TKIP or the first WPA, are shown and refused.

## What Wi-Fi is used for

Only the phone's own connections out: downloads and, where configured, remote inference. They use Wi-Fi when it has an address,
else the USB cable as before. One exception: an address in the cable's own subnet (your computer) still goes over the cable.
Today a download is **started from the web page over the USB cable** (`bmllm.net=usb`); the phone's screen has no download
control, so Wi-Fi alone cannot yet start one. `internet verified` appears after a server's certificate was accepted over Wi-Fi.

## What is protected, and what is not

- The phone serves nothing over Wi-Fi: no web page, no files, no WebDAV, no API, no DHCP. Attempts to connect get no reply.
  Nothing is passed between Wi-Fi and the cable.
- The password is kept in memory to join, is never written to storage, the log, the chat history or the serial console, and the
  typing buffer is wiped. If you type it over the **serial console** (`key ...`), your computer's terminal program sees and may
  record it, and the console's input buffers are not wiped.
- **Not protected:** others on the same network can see that the phone is there and which servers it talks to. On an open network
  they can also read everything that is not HTTPS, including name lookups. Name lookups are never encrypted, on any network.
- The phone still answers address (ARP) requests, as every device on a network must.
