cytoscape.min.js is Cytoscape.js 3.35.1 (MIT, see cytoscape.LICENSE), from
https://registry.npmjs.org/cytoscape/-/cytoscape-3.35.1.tgz (integrity sha512-Eq7vF+RzjDVmUrfm/FpgVHHhnHKEjHLhbLlvbLfsUnDYgQHZ3WoQzMUWPz5F5OCDSBmoobMmL5xGqvrPOmzcAg==).
It is inlined into the HTML that `designer graph` writes, so the page opens with no network.

graph-app.js connects the same page to a chat (the `show_graph` MCP App); it is ours, with no SDK.

fonts/ holds the three faces the page uses, inlined into the HTML as base64 so
it opens offline: Instrument Serif 400 (latin), Geist and Geist Mono (variable
weight, latin), all under the SIL Open Font License 1.1 (see the .LICENSE files
beside them). They come from the npm packages @fontsource/instrument-serif
5.3.1, @fontsource-variable/geist 5.3.1 and @fontsource-variable/geist-mono 5.3.1.
