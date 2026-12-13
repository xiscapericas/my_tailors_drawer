# Psyduck doing a PhD

This repo is a little home for a PhD in medical imaging: head-and-neck tumour segmentation on datasets like RADCURE and HECKTOR, with a lot of preprocessing, nnU-Net training, and coffee.

Doing my best — one experiment (and one headache) at a time.

![Psyduck at a desk with coffee, doing a PhD](assets/hi_psy_coffee.png)

## Archived work: RADCURE / HECKTOR medical imaging

The `radcure-medical-imaging` project developed a reproducible head-and-neck
medical image segmentation workflow for RADCURE and HECKTOR. The work covered:

- preprocessing CT and tumour annotations with TotalSegmentator;
- building combined organ, GTVp, and GTVn label maps for nnU-Net;
- training and evaluating nnU-Net experiments across RADCURE and HECKTOR;
- comparing training strategies, including epoch, architecture, and
  probability-output experiments;
- adding PET as a second nnU-Net input channel for HECKTOR;
- generating Dice, surface Dice, cohort-level HECKTOR-style DSCagg metrics,
  visualisations, and 3D Slicer-compatible prediction masks.

The project is currently on hold while research priorities move to new work.
The repository is being removed from public GitHub, but this summary preserves
the role it played in the PhD project.
