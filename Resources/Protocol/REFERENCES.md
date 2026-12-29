# References for protocol v3.1

This repository does not include figures from published papers, W-Radiology, or Radiopaedia, and it does not include the Word files that contained those figures. The citations below are the sources named by protocol v3.1. Open the article or page yourself. A citation is not a licence to copy the figure.

Published CT and measurement figures are landmarks for where to look. They are not MRI masks, and none of them is an approved cutoff plane.

## Cutoff definitions named by the protocol

| Topic | Source | Link |
|---|---|---|
| Coracoid base, three-point plane (`C_3pt`) | Gilliland L et al. Restoration of glenoid joint line: a three-dimensional analysis of scapular landmarks. JSES Int. 2023;7:478–484. | https://doi.org/10.1016/j.jseint.2023.01.012 |
| Shoulder MRI bone segmentation context | Hess H et al. Deep-Learning-Based Segmentation of the Shoulder from MRI with Inference Accuracy Prediction. Diagnostics. 2023;13:1668. | https://doi.org/10.3390/diagnostics13101668 |
| Proximal humerus metaphyseal zone (not the full H mask) | Blakeney WG et al. Development and assessment of 3-dimensional computed tomography measures of proximal humeral bone density. JSES Int. 2021. | https://doi.org/10.1016/j.jseint.2021.07.015 |
| Glenoid bone layers on CT (not the neck/body cutoff) | Eghbali P et al. Age- and sex-specific normative values of bone mineral density in the adult glenoid. J Orthop Res. 2023. | https://doi.org/10.1002/jor.25379 |
| Glenoid and scapular-neck measurements (Meier lines are not cutoffs) | Meier MP et al. Retrospective MRI analysis of 418 adult shoulder joints to assess the physiological morphology of the glenoid. BMC Med Imaging. 2025;25:35. | https://doi.org/10.1186/s12880-025-01568-6 |
| Coracoid and lateral clavicle, 10 mm ROI (`M_10mm`) | Kim DH, Jung GH, Cho CH. Anatomic Morphometry of the Coracoid Process and Lateral Clavicle for Management of Glenoid Bone Loss. Clin Orthop Surg. 2025;17:657–663. | https://doi.org/10.4055/cios24289 |
| Lateral clavicle axis (direction landmark for M, not the medial limit) | Zenker M et al. Three-dimensional morphometric analysis of the lateral clavicle and acromion. SAGE Open Med. 2022. | https://doi.org/10.1177/20503121221091395 |
| Multiplanar reconstruction of one series is not an independent acquisition | Nizinski J et al. Reliability of glenoid measurements performed using multiplanar reconstruction of magnetic resonance in patients with shoulder instability. Int Orthop. 2024. | https://doi.org/10.1007/s00264-024-06226-0 |
| Plane demonstration only (STL, not an MRI training set) | Sewify A et al. Shoulder 3D Ultrasound Mosaicking Dataset. Zenodo, 2026. | https://doi.org/10.5281/zenodo.20283247 |

## Other sources listed in the validation protocol

The validation protocol records these links as carried forward from protocol v2. They were not re-checked against the primary papers when this extension was packaged.

- Three-dimensional MRI bone models of the glenohumeral joint using deep learning (2020). https://pubmed.ncbi.nlm.nih.gov/33033803/
- Mask R-CNN segmentation of the humerus and scapula from PD-weighted axial shoulder MR images (2023). https://pubmed.ncbi.nlm.nih.gov/37750262/
- Deep-learning segmentation of the shoulder from MRI with inference accuracy prediction (2023). https://pubmed.ncbi.nlm.nih.gov/37238157/
- Comparing bone shape models from deep learning processing of MRI to CT-based models (2023). https://pubmed.ncbi.nlm.nih.gov/37719825/
- nnU-Net (2021). https://pubmed.ncbi.nlm.nih.gov/33288961/
- N4ITK (2010). https://pubmed.ncbi.nlm.nih.gov/20378467/
- Artifacts in musculoskeletal MRI (2001). https://pubmed.ncbi.nlm.nih.gov/11392291/
- Friedman et al., CT measurement of glenoid version (1992). https://pubmed.ncbi.nlm.nih.gov/1522089/
- Glenoid version: how to measure it? (2010). https://pubmed.ncbi.nlm.nih.gov/20452247/
- Metrics Reloaded (2024). https://pubmed.ncbi.nlm.nih.gov/38347141/
- Towards a guideline for evaluation metrics in medical image segmentation (2022). https://pubmed.ncbi.nlm.nih.gov/35725483/
- CLAIM (2020). https://pubmed.ncbi.nlm.nih.gov/33937821/
- STARD-AI (2025). https://pubmed.ncbi.nlm.nih.gov/40954311/
- DICOM PS3.3 Image Plane Module. https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.7.6.2.html
- NIfTI-1 FAQ. https://nifti.nimh.nih.gov/nifti-1/documentation/faq/
- ESSR MRI protocols: Shoulder. https://www.essr.org/content-essr/uploads/2016/10/ESSR-MRI-Protocols-Shoulder.pdf
- ACR MSK MRI parameters. https://accreditationsupport.acr.org/support/solutions/articles/11000061021-mri-exam-specific-parameters-msk-module
- ACR–SPR–SSR practice parameter for MRI of the shoulder. https://gravitas.acr.org/PPTS/GetDocumentView?docId=45

## Teaching pages that are not redistributed

Protocol drafts previously pointed at coronal teaching pages. Those images stay with their publishers:

- W-Radiology, Atlas of Shoulder MRI Anatomy. Use only under the publisher's terms. https://www.w-radiology.com/
- Radiopaedia shoulder MRI cases are published by their authors under the licence stated on each case page. https://radiopaedia.org/

Do not paste those pages into a manuscript, a prompt, or this repository unless the licence for that specific page allows it.

## Tools

- nnInteractive. https://arxiv.org/abs/2503.08373 and https://github.com/MIC-DKFZ/nnInteractive
- nnInteractive Agent. https://github.com/MIC-DKFZ/nninteractive-agent
- 3D Slicer. https://www.slicer.org/
- MONAI Label. https://github.com/Project-MONAI/MONAILabel

## Models used by consensus

See the root `NOTICE` file for model citations and licences. Weights are downloaded by the user after licence acceptance. They are not part of this repository.
