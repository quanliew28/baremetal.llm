# Internet for the phone over the USB cable

The phone starts without a way out (`standalone`). A boot word chooses another role; nothing on the computer changes by itself.

| Role | Way out | State |
| --- | --- | --- |
| `bmllm.net_role=helper` | a program on the computer passes on encrypted bytes for the names it allows | VERIFIED HOST-ASSISTED (macOS) |
| `bmllm.net_role=client` | the computer shares its internet and gives the phone an address | IMPLEMENTED BUT UNVERIFIED with a real router |
| `bmllm.net_role=static`, `net_ip=`, `net_gw=`, `net_dns=` | addresses given by hand | IMPLEMENTED BUT UNVERIFIED for a way out |

## The helper (macOS; Linux needs the right to use ports 53 and 443)

1. Start the phone with `bmllm.net_role=helper`. The computer gets the address 192.168.77.2.
2. In `tools/phase36`, run `python3 -c "import relay,time; relay.Relay('192.168.77.2'); time.sleep(3600)"`.
3. Open http://192.168.77.1, type the code from the phone's screen, choose Files, then "Download a model".

The relay answers the phone alone, and only for the hosts in its list `HOSTS`. Ending it closes the way out.

## macOS internet sharing (`client`, not yet tried)

1. Start the phone with `bmllm.net_role=client`.
2. System Settings, General, Sharing, Internet Sharing: share from Wi-Fi to the phone's network interface.
3. The address the phone got is on its screen. Its page answers only the computer.
4. Turn Internet Sharing off afterwards.

## Linux (`client`, not yet tried)

With NetworkManager, set the phone's interface to "Shared to other computers" (`ipv4.method shared`); undo it afterwards.

## If it does not work

`/api/network` (the line under the download button) says how far the phone has come:

| Word | Meaning |
| --- | --- |
| `link_down` | the cable or its network is not up |
| `configuring`, `no_dhcp_server` | nobody gives the phone an address: sharing is off, or shares to another interface |
| `local_ready` | `standalone`: no way out was asked for |
| `degraded` | a gateway without a name server, or the other way round |
| `routed` | address, gateway and name server are there; this does not prove that the internet answers |
