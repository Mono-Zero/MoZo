# MoZo

A small chat model, trained from scratch, that runs entirely in your browser. No server, no API, nothing leaves your device.

MoZo has no coding ability and no world knowledge. It talks, in a dry, tired voice, and that is the whole job.

## How it works

- **Model.** A 29.6M parameter GPT: 8 layers, width 512, 8 heads, 512 token context, 8k byte-level BPE vocabulary. Trained from scratch in PyTorch.
- **Training.** Pretrained on plain text (US government publications and openly licensed text from Common Pile), then fine-tuned on generated chat data, with loss only on MoZo's replies.
- **In the browser.** Weights are exported as int8 and run by a small plain-JavaScript runtime inside a Web Worker. The 8-bit export matches full precision to three decimals of validation loss.
- **Router.** A typo-tolerant phrase matcher answers common lines instantly. The model answers when nothing matches well. Repeat detection is plain code, because a model this small cannot count repeats.
- **Learn from chats.** Off by default. When on, thumbs up and down teach it replies, stored in your browser only and never sent anywhere.

## Web lookup (optional, off by default)

With the switch on, a message that has a link and a word like "look up" or "read" makes the page read that one page as text. Only the link is sent, to `web/api/fetch.js`, a small Vercel function that identifies itself as MoZoBot. It checks `robots.txt`, fetches the single page, strips it to text and sends it back. The browser then picks the sentences that match the question. Nothing is stored, nothing is learned from the page, and the function never follows links, logs in or gets past a block. It refuses private and internal addresses. `web/bot.html` is the page site owners can read about the bot.

## Run it

The page loads model files over HTTP, so it has to be served, not opened as a file:

    cd web
    python3 -m http.server 8000

Then open http://localhost:8000. The first load downloads about 28 MB. A plain file server can't run the fetch function, so web lookup only works when deployed, or locally with `npx vercel dev`.

## Rebuild it

Needs Python 3, PyTorch and a GPU for the training steps.

    python3 -m venv ~/mozo-env
    ~/mozo-env/bin/pip install torch numpy "tokenizers<1" datasets

    ~/mozo-env/bin/python fetch_text.py --mb 300     # pretraining text
    python3 gen.py                                    # chat data
    ~/mozo-env/bin/python train.py tok                # tokenizer
    ~/mozo-env/bin/python train.py pretrain           # pretrain
    ~/mozo-env/bin/python train.py chat               # chat fine-tune
    ~/mozo-env/bin/python train.py talk               # try it in the terminal
    ~/mozo-env/bin/python export.py                   # int8 shards into web/model
    python3 build_page.py                             # web/index.html

`tokenizers` is pinned below 1.0 because 1.0 removed training. Changing the chat data means deleting `mozo.pt` before running `chat` again.

## Files

| File | What it does |
| --- | --- |
| `fetch_text.py` | Builds the pretraining text from Common Pile |
| `gen.py` | Generates the chat data and holds the intents and replies |
| `train.py` | Tokenizer, pretraining, chat fine-tune, terminal chat |
| `export.py` | Quantizes the weights and writes `web/model` |
| `build_page.py` | Builds `web/index.html` from the template, runtime and intents |
| `page.template.html` | The chat page |
| `mozo-runtime.js` | Tokenizer and model forward pass in plain JavaScript |
| `web/` | What gets deployed: the page, the model and the fetch function |
| `web/api/fetch.js` | MoZoBot, the one-page text fetcher for web lookup |
| `web/bot.html` | Public page describing MoZoBot and how to block it |

## Data

Pretraining text comes from US government publications and Common Pile subsets chosen by license. The plan and the license class of each source are written to `DATA.pretrain.md` when you run `fetch_text.py`. The chat data is generated from templates in `gen.py`.

## Limits

It is a 30M model. It will misread things, repeat itself sometimes, and say odd things to lines it has never seen. That is expected.

## License

MIT, see `LICENSE`. This covers the code. Pretraining text keeps its own licenses, listed in `DATA.pretrain.md`.
