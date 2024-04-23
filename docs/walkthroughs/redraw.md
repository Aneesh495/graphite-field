# Redraw the shadow inside one region

Select **Redraw region** and draw around the right object and its cast shadow. Use **Keep out** across the vase's shoulder. Pick **Left** under New shadow and apply. Undo should recover the previous pixels. Redo opens the child snapshot. To use repeatable coordinates, open **Rectangle coordinates** and use `0.56, 0.53, 0.96, 0.87` for the region and `0.67, 0.55, 0.82, 0.67` for the protected rectangle.

[The renderer](../../graphite_field/render.py) composites only eligible pixels and preserves the source marks. [The demo operator](../../graphite_field/operator.py) records the IDs, protected mask and PDF. [The verifier](../../graphite_field/evidence.py) re-renders the two drawings, checks the mask independently, and reproduces the generation with the bound checkpoint.
