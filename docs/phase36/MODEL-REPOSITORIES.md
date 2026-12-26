# Models from repositories

- **Address:** `owner/repository/file.gguf` (Hugging Face), or a full `https://` address. Plain `http://` only to a private
  address, for a server at home.
- **Before anything is loaded** the phone asks for the size and shows it; the person then starts the download.
- **Check:** the SHA-256 the server names, or one typed by the person. The page says which of them matched, or that there was none.
- **Models behind a login:** a token can be typed. It goes only to the host it was meant for, is not kept and not logged, but it
  crosses the cable to the phone unencrypted.
- **Where it is kept:** in the phone's memory until a restart. Permanent storage on the phone waits for the owner's choice of a region.
- **Which files run:** the phone reads the header after the download and says so if it cannot run the model. Q4_1 tensors, which
  also occur in files named "Q4_0" (seen in `bartowski/SmolLM2-135M-Instruct-GGUF`), run on the CPU (HOST TESTED; not yet on
  the phone).
- **Not there:** a list or search of repositories, files in several parts in one step, a check of the header before the whole
  file is loaded. PROPOSED: read the first megabytes, and refuse a file that cannot run before the rest is fetched.

## Before the whole file is there

The download stops a file the phone cannot run once its header is in, and says that a file in several parts has to be
fetched part by part: see DOWNLOAD-MANAGER.md, "A file the phone cannot run".
