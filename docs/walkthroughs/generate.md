# Generate an editable moonlit study

Run `graphite serve --checkpoint graphite-field-local-47.pt`, open the local page, and select **Load study**. The prompt names one lamp at center, one sphere at left, and one vase at right. Set a different seed to start another drawing. The supplied study uses seed 42 and rough paper.

[The prompt parser](../../graphite_field/core.py) maps the text into named slots with normalized centers. [The learned engine](../../graphite_field/net.py) predicts a local mask and pressure-bearing mark windows. [The renderer](../../graphite_field/render.py) materializes the visible layers from those marks. Use the **Layers** panel or choose **Edit a stroke** to inspect a mark.
