# Programmatic Solutions for Automatically Solving Physical Jigsaw Puzzles from Images or Live Video

## Executive summary

There is **no single mature, general-purpose open-source library** that reliably solves arbitrary **physical** jigsaw puzzles end-to-end from unconstrained images or live video. Instead, the current state of practice is a **stack**: general computer-vision libraries for capture, segmentation, contours, descriptors, and geometric reasoning; graph/optimization tooling for global assembly; and a relatively small set of research or hobby repositories that implement specialized matching and assembly logic. In controlled settings, classical pipelines based on **piece isolation, contour extraction, corner finding, edge typing, color/texture compatibility, and graph-based placement** can work surprisingly well. In harder settings—overlap, erosion, missing pieces, ambiguous texture, repeated patterns, or arbitrary fragment shapes—recent work increasingly relies on **deep learning**, **graph/diffusion models**, or **line/curve-based compatibility cues**, and still often benefits from human-in-the-loop review. citeturn17view1turn16view2turn17view2turn16view4turn35view0turn14search17turn31search14

The most pragmatic path today depends on your end goal. If you want a fast prototype for ordinary consumer puzzles with pieces spread apart on a table, the best starting point is usually **Python + OpenCV + scikit-image + Shapely + NetworkX**, optionally with a reference image. If you need robust segmentation from cluttered photos or live video, add **PyTorch/Torchvision or TensorFlow** for instance segmentation. If you need to handle **eroded, irregular, or archaeological fragments**, the literature and tooling shift toward **polygonal/fragment reassembly**, **multi-view capture**, **3D scanning/photogrammetry**, and more sophisticated global solvers such as relaxation labeling, loop closure, or learned graph/diffusion methods. citeturn21search3turn9search1turn22search13turn22search10turn11search0turn11search1turn11search2turn7search1turn35view0turn16view4

Capture quality is often the dominant factor. The strongest low-cost setup is usually an **overhead camera or phone**, rigidly mounted, with **diffuse lighting**, a **high-contrast matte background**, **non-overlapping pieces**, and **camera calibration or fiducials** for rectification. For contour-heavy systems, a **two-pass capture**—one pass optimized for silhouette extraction and another for color/texture—can materially improve accuracy. If you need live assistance rather than full autonomous solve, a real-time system that continuously segments, tracks, scores candidate neighbors, and overlays suggestions is feasible; what is usually *not* truly real-time is the full combinatorial global assembly for large numbers of loose pieces. citeturn17view2turn27view0turn35view0turn25search0turn25search3turn12search6turn12search10turn13search3turn29search8

## Software landscape

The current ecosystem falls into two layers. The first layer consists of **general-purpose libraries** that provide the primitives every solver needs: thresholding, morphology, contours, region measurements, geometric distances, graph matching, segmentation networks, feature matching, homographies, and sometimes 3D registration. The second layer consists of **puzzle-specific repositories**, which are typically narrower, less standardized, and often tuned to a particular puzzle morphology or capture assumption. citeturn21search3turn9search1turn22search13turn22search10turn11search0turn11search1turn11search2

### Core libraries and frameworks

| Library / framework | Main language surface | License | What it contributes to puzzle solving | Maturity | Ease of use | Notes / source |
|---|---|---:|---|---|---|---|
| OpenCV | C++, Python, Java and others | Apache-2.0 | Contours, Canny, morphology, homography, descriptor matching, ArUco/ChArUco, optional CUDA acceleration | Very high | Medium | Official docs cover contours, homography, calibration, feature matching, ArUco, and CUDA Canny. citeturn21search3turn10search10turn10search9turn25search0turn12search6turn10search3 |
| scikit-image | Python | BSD-3-Clause | Thresholding, morphology, `label`, `regionprops`, `find_contours`, polygon approximation, blur metrics | High | High | Particularly good for rapid segmentation and measurement pipelines. citeturn22search0turn9search1turn9search13turn9search17 |
| Shapely | Python | BSD-3-Clause | Polygon cleanup, simplification, Boolean ops, distances, Hausdorff distance | High | Medium | Useful after contour extraction, when pixel masks become vector geometry. citeturn22search13turn9search2turn9search6 |
| NetworkX | Python | BSD-3-Clause | Compatibility graphs, connected components, maximum-weight matching, graph analytics | High | High | Strong fit for pairwise-candidate graphs and island assembly. citeturn22search10turn9search15turn9search7 |
| PyTorch + Torchvision | Python, C++ backend | BSD-style / BSD-3-Clause for torchvision | Mask R-CNN and custom vision models for instance segmentation, detection, and learned compatibility | Very high | Medium | Best when piece isolation from clutter is the bottleneck. citeturn24view1turn23search2turn11search0turn11search8 |
| TensorFlow + Model Garden | Python, C++ APIs | Apache-2.0 | U-Net-style segmentation, Mask R-CNN examples, training/deployment ecosystem | Very high | Medium | Good alternative to PyTorch if you already deploy in TensorFlow. citeturn24view0turn11search1turn23search7 |
| Open3D | Python, C++ | MIT | ICP/global registration, point clouds, geometric processing for multi-view/3D fragment workflows | High | Medium | Relevant when you move beyond 2D still images into photogrammetry or scanned fragments. citeturn22search7turn11search2turn11search6 |
| MATLAB Image Processing + Computer Vision Toolboxes | MATLAB | Proprietary | `regionprops`, feature matching, registration, rapid algorithm prototyping | Very high | High | Excellent for research prototyping; weaker for low-friction open deployment. citeturn11search3turn21search2turn11search19 |

A practical conclusion emerges from this table. If you want the shortest path to a working prototype, **OpenCV + scikit-image + Shapely + NetworkX** is the most balanced stack. If your images contain clutter, hands, shadows, or overlapping pieces, **Torchvision Mask R-CNN** or a **TensorFlow segmentation model** is usually the upgrade that matters most. If you need arbitrary 3D fragments or want to fuse many viewpoints, **Open3D** becomes important. citeturn21search3turn9search1turn22search13turn22search10turn11search0turn11search1turn11search2

### Puzzle-specific open-source projects

*Ease-of-use and maturity below are analytical judgments based on repository scope, activity, documentation, and visible releases.*

| Project | Language | License | Core features | Maturity | Ease of use | Notes / source |
|---|---|---:|---|---|---|---|
| **Zolver** | Python | MIT | Real and generated puzzles; thresholding, morphology, contour detection, edge classification, color + shape matching, GUI/CLI | Strong student/research prototype | Medium | 223 commits, 205 stars; among the most complete Python repos for physical-style puzzles. citeturn17view1 |
| **PuzzleSolver 2019** | Not clearly exposed on page | Visible repo, license not captured in current page excerpt | Solves from shapes of edges; can help with partially completed puzzles | Mature hobby project | Medium | Explicitly optimized for interlocking puzzles of roughly uniform size; 109 stars. citeturn16view2 |
| **jigsawlutioner** | PHP | MIT | Per-piece image workflow; border extraction, corner finding, side normalization, side matching, piece recognition | Mature niche project | Medium | Strong on black/low-texture puzzles; currently reports best results on Ravensburger-style forms. citeturn17view2 |
| **Alya0 Jigsaw-Puzzle-Solver** | Python | No visible OSS license on page | Background removal, contours, edge typing, optional hint image with SIFT | Early project | High | Clear algorithm write-up; good educational starting point. citeturn19view0 |
| **RL_puzzle_solver** | Python | CC0-1.0 | Relaxation labeling, line-based compatibility, arbitrary-shape prepared pieces, ACCV 2024 code | Active research code | Medium | Best fit for line/curve dominated fragments and degraded imagery. citeturn16view4turn16view8 |
| **PuzzleSolving-tool** | JavaScript + Python | No visible OSS license on page | Synthetic piece generator, debugger/visualizer, challenge packaging | Useful utility project | High | Better as a dataset/debugging tool than as a full solver. citeturn18view1turn19view1 |
| **RePAIRProject/2DPuzzleSolving-tool** | JavaScript + Python | No visible OSS license on page | More flexible generator with missing pieces, erosion, smooth cuts, alpha masks | Useful utility project | High | Excellent for stress-testing before you have real data. citeturn34view0 |
| **PowerfulPuzzling** | Python | No visible OSS license on page | Works with **islands** of pre-connected pieces; contour unrolling + DTW on shape and color | Early research/hobby project | Medium | Interesting because it targets the practical case where users already merged some pieces. citeturn18view2turn16view6 |
| **puzzle-image-segmentation** | Jupyter Notebook / Python workflow | No visible OSS license on page | Mask R-CNN piece segmentation; ROI extraction; SIFT placement against box image | Early ML prototype | High | Useful reference if the task is “photo of a piece + photo of the box.” citeturn18view3turn19view2 |
| **jkminder/jigsaw-puzzle-solver** | Python | GPL-3.0 | Introductory OpenCV-based auto solver | Early project | High | Better as starter code than as a production base. citeturn20view0 |

The headline from the repository survey is that **Zolver**, **jigsawlutioner**, **PuzzleSolver**, and **RL_puzzle_solver** are the most informative starting points if you want end-to-end solver logic, while **PuzzleSolving-tool** and its **RePAIR fork** are disproportionately valuable for benchmarking, synthetic-data generation, and debugging. citeturn17view1turn17view2turn16view2turn16view4turn18view1turn34view0

## Academic foundations and algorithms

The academic literature splits into three broad streams: **classical shape- and image-based matching**, **graph/optimization-based global assembly**, and **deep-learning approaches** that learn local compatibility, global arrangement, or both. For physical jigsaw solving, the most relevant lesson is not that one family has won universally, but that **hybrid systems**—shape + texture + graph consistency + capture priors—remain the strongest practical design. citeturn29search5turn29search0turn29search8turn14search4turn30search7turn31search14

### Foundational computer-vision building blocks

| Topic | Representative paper | Why it matters here |
|---|---|---|
| Edge detection | **Canny, 1986** citeturn13search3 | Still the canonical pre-step for binary contour extraction and boundary cleanup. |
| Shape descriptors | **Belongie, Malik, Puzicha, Shape Contexts, 2000/2002** citeturn13search8turn13search0 | Strong baseline for matching sampled contour points under moderate deformation/noise. |
| Local texture descriptors | **Lowe, SIFT, 2004** citeturn13search1turn13search9 | Useful when color/texture on the piece face is informative and rotations or scale vary. |
| Fast binary descriptors | **Rublee et al., ORB, 2011** citeturn13search10turn13search6 | Lower-cost alternative to SIFT for real-time-ish matching, with less robustness in some cases. |

These are not “jigsaw solvers” by themselves, but they underpin most practical systems. A classical physical-puzzle pipeline usually uses **Canny or thresholding to produce contours**, then **shape-context-like or Hausdorff-style contour comparisons**, and optionally **SIFT/ORB-like visual descriptors** for the face or edge neighborhoods. citeturn13search3turn13search0turn13search1turn9search2

### Key puzzle and fragment-reassembly papers

| Paper | Short summary | Practical takeaway |
|---|---|---|
| **Freeman & Garder, Apictorial Jigsaw Puzzles, 1964** citeturn28search0 | Early computational treatment of apictorial puzzle solving. | Historical origin of shape-only matching for arbitrary pieces. |
| **Kong & Kimia, On Solving 2D and 3D Puzzles Using Curve Matching, 2001** citeturn29search7turn29search14 | Uses partial curve fitting to generate likely candidate matches. | Important if your pieces are irregular and contour-dominant. |
| **McBride & Kimia, Archaeological Fragment Reconstruction Using Curve-Matching, 2003** citeturn15search3turn15search4 | Extends curve-matching ideas for archaeological fragments. | Strong conceptual bridge from consumer jigsaw to eroded fragments. |
| **Yao & Shao, A Shape and Image Merging Technique to Solve Jigsaw Puzzles, 2003** citeturn29search5 | Combines shape and image cues with cyclic growth. | Early hybrid method; still a good mental model. |
| **Nielsen et al., Solving Jigsaw Puzzles Using Image Features, 2008** citeturn29search0turn29search4 | Emphasizes image features over piece shape. | Best when shape is less discriminative than texture/color. |
| **Cho, Avidan, Freeman, A Probabilistic Image Jigsaw Puzzle Solver, 2010** citeturn6search7turn6search18turn29search8 | Landmark probabilistic formulation for square-piece puzzles; introduced common metrics. | Essential reference for evaluation vocabulary and compatibility modeling. |
| **Pomeranz, Shemesh, Ben-Shahar, A Fully Automated Greedy Square Jigsaw Puzzle Solver, 2011** citeturn8search5turn28search15 | Greedy large-scale square-puzzle solver with strong empirical performance. | Important baseline for greedy assembly logic. |
| **Gallagher, Jigsaw Puzzles with Pieces of Unknown Orientation, 2012** citeturn29search16 | Explicitly addresses unknown rotations. | Highly relevant when pieces are imaged arbitrarily. |
| **Paikin & Tal, Solving Multiple Square Jigsaw Puzzles with Missing Pieces, 2015** citeturn28search17 | Handles mixed bags and missing pieces. | Useful mental template for production systems where the bag is messy. |
| **Son et al., Solving Small-Piece Jigsaw Puzzles by Growing Consensus, 2016** citeturn8search17 | Consensus-growing assembly; reports direct, neighbor, largest-component, perfect-reconstruction metrics. | Good for understanding global consistency beyond local pair scores. |
| **Yu, Russell, Agapito, Solving Jigsaw Puzzles with Linear Programming, 2016** citeturn28search11 | Uses LP relaxations for global arrangement. | Important when greedy assembly gets trapped by local ambiguities. |
| **Huroyan, Chen, Lerman, Graph Connection Laplacian, 2020** citeturn14search4turn14search16turn8search4 | Recovers orientations and assembly via a graph-connection framework. | Strong graph-theoretic alternative to purely greedy strategies. |
| **Harel et al., Crossing Cuts Polygonal Puzzles, 2021** citeturn7search1turn8search14 | Formalizes polygonal puzzles from crossing cuts; proposes a spring-mass style layered solver. | One of the best references for non-square, polygonal pieces. |
| **Harel et al., Pictorial and Apictorial Polygonal Jigsaw Puzzles, 2024** citeturn7search15turn7search19 | Extends polygonal-puzzle theory and evaluation. | Relevant if you want principled arbitrary-shape synthetic benchmarks. |
| **Le & Li, JigsawNet, 2019** citeturn30search0turn30search7turn30search2 | CNN-based pairwise compatibility plus loop-closure global composition for shredded images. | Very relevant for irregular fragments and learned local compatibility. |
| **Hosseini et al., PuzzleFusion, 2023** citeturn14search17turn14search1turn14search9 | Diffusion model for spatial puzzle solving. | Valuable if you want end-to-end learned global pose prediction. |
| **Scarpellini et al., DiffAssemble, 2024** citeturn31search14 | Unified graph-diffusion model for 2D and 3D reassembly. | One of the most directly relevant modern learned frameworks. |
| **Liu et al., Solving Masked Jigsaw Puzzles with Diffusion Vision Transformers, 2024** citeturn7search18 | Uses diffusion + ViT for image/video jigsaws with missing information. | Most relevant when you want missing-piece tolerance or video-style reasoning. |
| **Tsesmelis et al., RePAIR dataset and benchmark, 2024** citeturn35view0turn35view1 | Introduces a realistic 2D/3D benchmark of real fractured fresco fragments. | Critical reality check: real fragments remain much harder than synthetic puzzles. |
| **Khoroshiltseva et al., Nash Meets Wertheimer, 2024** citeturn14search6turn16view4 | Uses line continuity and game-theoretic relaxation labeling, intentionally ignoring standard color/shape cues. | Very relevant for low-texture or degraded pieces with strong line motifs. |
| **Shahar, Elkin, Ben‑Shahar, The Missing GAP, 2026 preprint** citeturn14search7turn14search3 | Introduces GAP, a synthetic benchmark modeled on real archaeological fragment statistics, plus PuzzleFlow. | Important but still a fresh preprint; promising for arbitrary eroded shapes. |

The literature strongly suggests a progression. For **clean, separated pieces**, handcrafted geometry and color often suffice. For **unknown orientations, mixed bags, or many pieces**, graph/LP/consensus methods matter. For **eroded and arbitrary fragments**, learned or line-based compatibility plus stronger global composition become more attractive. citeturn29search8turn29search16turn28search17turn14search4turn30search7turn16view4turn35view0

## Capture and preprocessing

For physical puzzles, capture design is not a peripheral concern; it is often the main determinant of whether the downstream algorithms are easy or nearly impossible. The highest-confidence recommendations from the literature and project pages are: keep pieces **non-overlapping**, maximize **boundary contrast**, minimize **shadows and reflections**, avoid perspective skew through **top-down capture or calibration**, and maintain enough resolution that piece boundaries remain stable after thresholding. RePAIR’s real-world acquisition pipeline is an upper-bound example: a **lighting box**, a **turntable**, **18 viewpoints**, a **structured-light scanner**, and an additional **24.2 MP Sony α7c** for high-resolution texture mapping. Princeton’s earlier “Griphos” system likewise used a **turntable**, **laser rangefinder**, **flatbed scanning**, and multi-view acquisition. citeturn35view0turn27view0

For ordinary consumer puzzles, you usually do **not** need the full RePAIR/Griphos stack. A practical low-cost analog is an **overhead phone or webcam on a fixed mount**, a **matte black or matte white background** chosen to contrast with the pieces, and **diffuse side or top lighting**. If contour quality is paramount, the best public hobby guidance I found comes from **jigsawlutioner**: use a **backlight** or silhouette-friendly image for border extraction, and optionally capture a separate normally lit color image in the same pose for texture. That advice is consistent with both OpenCV’s contour requirements and broader capture best practice. citeturn17view2turn10search10turn9search0

A good capture decision matrix is straightforward. If the goal is **piece detection and offline solving**, use a single top-down still image with ample margin between pieces. If the goal is **piece-by-piece cataloging**, use a small scan station where each piece is imaged or video-scanned individually in a repeatable pose. If the goal is **live help during tabletop assembly**, use a fixed overhead camera, fiducials around the workspace, and a tracker that treats the table as a rectified plane. If the goal is **damaged or archaeologically realistic fragments**, step up to multi-view photogrammetry or scanning. RePAIR explicitly recommends camera-based multi-view reconstruction and also points to Meshroom, Metashape, and COLMAP when 3D reconstruction is required. citeturn27view1turn35view0turn33search0

The preprocessing pipeline should usually follow this order:

```mermaid
flowchart LR
    A[Capture] --> B[Calibration or planar rectification]
    B --> C[Background removal]
    C --> D[Mask cleanup]
    D --> E[Connected components or instance masks]
    E --> F[Contour extraction]
    F --> G[Corner and edge analysis]
    G --> H[Texture, line, or color descriptors]
    H --> I[Pairwise candidate graph]
    I --> J[Global assembly]
    J --> K[Overlay, export, or human review]
```

For classical segmentation, OpenCV and scikit-image give you the standard toolbox: **thresholding**, **morphological closing/opening**, **connected-component labeling**, **`findContours`**, **`regionprops`**, and contour approximation/simplification. scikit-image’s own region-labeling example explicitly demonstrates a sequence of **Otsu thresholding**, **binary closing**, **border-artifact removal**, and **region filtering**, which maps almost perfectly to puzzle-piece isolation. citeturn9search17turn9search1turn26search2turn10search10

When the background is cluttered or pieces overlap, classical thresholding becomes brittle; this is the point where instance segmentation begins to pay for itself. RePAIR’s camera-based reconstruction workflow used **segmentation masks** to avoid reconstructing the background scene and specifically reports building on **Mask R-CNN**. The independent **puzzle-image-segmentation** project reached **84% average mask IoU** and **87% average box IoU** on its small annotated dataset, which is not a benchmark result for arbitrary puzzles, but is still useful evidence that segmentation-first pipelines are practical for puzzle imagery. citeturn35view0turn16view7

For live video, I recommend treating the table as a calibrated 2D plane. OpenCV’s homography and planar-object documentation is well aligned with this approach, and **ArUco/ChArUco boards** are useful if you want robust pose estimation or periodic re-calibration of the workspace. That lets you rectify each frame into a consistent tabletop coordinate system, after which segmentation, contour extraction, and candidate matching can operate on a stable geometry. citeturn25search0turn25search3turn10search3turn10search7turn10search17

## Practical implementation stacks

A useful way to think about implementation is to choose one of three stacks: a **classical CPU-first stack**, an **ML-assisted 2D stack**, or a **multi-view/3D stack** for difficult fragments.

The **classical stack** is the best fit for separated consumer-puzzle pieces. The dependencies are modest: `opencv-python`, `scikit-image`, `numpy`, `scipy`, `shapely`, and `networkx`. OpenCV provides contours, morphology, feature matching, and planar geometry; scikit-image adds elegant segmentation and measurement APIs; Shapely gives you geometry cleanup and distances; NetworkX gives you graph matching and island reasoning. This stack is cheap to run, easy to debug, and production-friendly for constrained capture—but it degrades fast when you have overlap, strong specularities, or highly ambiguous piece faces. citeturn21search3turn9search1turn22search13turn22search10

The **ML-assisted 2D stack** adds piece masks, robust detection, and optionally learned compatibility. A typical dependency set is `torch`, `torchvision`, `opencv-python`, `albumentations` or equivalent augmentation, and a lightweight experiment framework. Torchvision’s **Mask R-CNN** is the natural starting point because it already exposes an instance-segmentation model and a fine-tuning tutorial. TensorFlow plus Model Garden is a credible alternative if your deployment environment already uses TensorFlow. This stack usually gives the biggest boost when the capture conditions are uncontrolled, but it raises labeling cost, GPU requirements, and MLOps complexity. citeturn11search0turn11search8turn24view1turn11search1turn23search7turn24view0

The **multi-view/3D stack** becomes appropriate when 2D alone throws away too much information. RePAIR uses a structured-light scanner plus high-resolution photography; Princeton’s Griphos used flatbed scans, laser ranging, and a turntable; the RePAIR starter pack points to Open3D for point clouds and to Meshroom, Metashape, and COLMAP for reconstruction. This route is more expensive and slower, but it is the right answer for **eroded, broken, thick, or double-sided fragments** where side-wall geometry matters. citeturn35view0turn27view0turn27view1turn11search2

### Example classical Python stack

The following example is intentionally modest. It does **piece isolation and vectorized contours**; it is not a full solver, but it gives a solid starting point for downstream edge typing and matching.

```python
from __future__ import annotations

import cv2
import numpy as np
from dataclasses import dataclass
from typing import List, Tuple

from skimage.measure import label, regionprops, find_contours
from skimage.morphology import binary_closing, remove_small_objects, disk
from shapely.geometry import Polygon


@dataclass
class Piece:
    bbox: Tuple[int, int, int, int]           # x, y, w, h in full image
    mask: np.ndarray                          # uint8 mask in crop coordinates
    crop_bgr: np.ndarray                      # BGR crop
    contour_xy: np.ndarray                    # Nx2 contour in crop coordinates
    polygon: Polygon                          # simplified vector geometry


def segment_pieces(image_bgr: np.ndarray,
                   invert: bool = False,
                   min_area_px: int = 3000) -> List[Piece]:
    """
    Segment non-overlapping puzzle pieces on a contrasting background.

    Assumptions:
      - camera is roughly top-down
      - pieces do not overlap
      - background color contrasts with the pieces
    """
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    # Otsu threshold
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if invert:
        bw = 255 - bw

    # Morphological cleanup
    bw_bool = bw > 0
    bw_bool = binary_closing(bw_bool, disk(3))
    bw_bool = remove_small_objects(bw_bool, min_size=min_area_px)

    labels = label(bw_bool)
    pieces: List[Piece] = []

    for region in regionprops(labels):
        minr, minc, maxr, maxc = region.bbox
        h, w = maxr - minr, maxc - minc
        if region.area < min_area_px:
            continue

        crop = image_bgr[minr:maxr, minc:maxc].copy()
        crop_mask = (labels[minr:maxr, minc:maxc] == region.label).astype(np.uint8) * 255

        # Extract longest contour in crop coordinates
        contours = find_contours(crop_mask, level=127.5)
        if not contours:
            continue
        contour = max(contours, key=len)
        contour_xy = np.stack([contour[:, 1], contour[:, 0]], axis=1)  # x, y

        # Vectorize and simplify
        poly = Polygon(contour_xy).buffer(0)
        poly = poly.simplify(tolerance=1.5, preserve_topology=True)

        pieces.append(
            Piece(
                bbox=(minc, minr, w, h),
                mask=crop_mask,
                crop_bgr=crop,
                contour_xy=contour_xy,
                polygon=poly,
            )
        )

    return pieces
```

This code relies on exactly the capabilities that the official OpenCV, scikit-image, and Shapely documentation emphasizes: thresholding/contours, labeling and region measurements, morphology, and vector geometry operations. In practice, the next layer would add **corner detection**, **edge segmentation**, **straight/indent/outdent classification**, and then **pairwise compatibility scoring** on shape and image cues. citeturn10search10turn9search17turn9search1turn22search13turn9search2

### Example ML-assisted mask extraction

If cluttered backgrounds are the problem, move piece isolation into instance segmentation.

```python
from __future__ import annotations

import torch
from torchvision.models.detection import maskrcnn_resnet50_fpn
from torchvision.transforms.functional import to_tensor
import cv2
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = maskrcnn_resnet50_fpn(weights="DEFAULT").to(device).eval()

def predict_piece_masks(image_bgr: np.ndarray, score_thresh: float = 0.85):
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    x = to_tensor(rgb).to(device)

    with torch.no_grad():
        pred = model([x])[0]

    masks = []
    for score, mask, box in zip(pred["scores"], pred["masks"], pred["boxes"]):
        if float(score) < score_thresh:
            continue
        m = (mask[0].cpu().numpy() > 0.5).astype(np.uint8) * 255
        b = box.cpu().numpy().astype(int)
        masks.append({"score": float(score), "mask": m, "box": b.tolist()})
    return masks
```

Torchvision’s official documentation exposes **Mask R-CNN** directly, and the fine-tuning tutorial is a good template if you want to train on your own puzzle imagery rather than use generic pretraining. citeturn11search0turn11search8turn24view1

### Recommended stacks by objective

| Objective | Recommended stack | Why it is the right starting point | Main trade-off |
|---|---|---|---|
| Separated pieces, controlled lighting, offline assembly | OpenCV + scikit-image + Shapely + NetworkX | Fastest path, easiest debugging, no labeling burden | Sensitive to clutter and overlap |
| Photo of one piece plus box image | Mask R-CNN or U-Net for piece isolation, then SIFT/ORB or learned retrieval | Mirrors the approach of puzzle-image-segmentation | Requires annotated data if the environment is varied |
| Live tabletop assistant | Fixed overhead camera, homography rectification, per-piece tracking, classical or light ML masks | Stable planar geometry and fast feedback loop | Full global solve still scales poorly |
| Eroded or arbitrary fragments | Open3D + photogrammetry/scan pipeline + graph/diffusion or relaxation-labeling solver | Preserves fracture geometry lost in a single RGB image | Much higher system complexity and cost |

These stack recommendations align closely with the published tool and paper ecosystem: simple 2D repos succeed under controlled conditions, while RePAIR and related papers show why more realistic fragments demand stronger acquisition and more sophisticated solvers. citeturn17view1turn17view2turn18view3turn35view0turn31search14

## Evaluation, datasets, workflow, and development effort

The square-puzzle literature converged on four useful metrics: **direct comparison**, **neighbor comparison**, **largest component**, and **perfect reconstruction**. Huroyan et al. explicitly summarize these definitions from earlier work: direct comparison counts pieces whose **location and orientation** are correct; neighbor comparison measures how many adjacent pairs are correct; largest component measures the size of the largest correctly assembled connected set; perfect reconstruction is the exact-solve indicator. Son et al. restate the same family of metrics. These are still useful for physical puzzles, but they should be extended with segmentation and tracking metrics whenever the front-end is image- or video-based. citeturn8search4turn8search17

For image- or video-driven physical systems, I recommend adding five practical metrics of your own. First, **mask IoU / box IoU** for the detection stage. Second, **pairwise edge precision/recall** for candidate matching. Third, **translation and rotation error** per placed piece in tabletop coordinates. Fourth, **time-to-first-correct-match** and **time-to-complete-assembly**. Fifth, for live video, **tracking identity stability** and end-to-end **latency** from frame capture to suggestion overlay. The puzzle-image-segmentation project provides a concrete example of tracking segmentation quality with **mask IoU** and **box IoU**. citeturn16view7

### Datasets and synthetic data sources

| Dataset / source | What it contains | Best use | Notes / source |
|---|---|---|---|
| **MIT dataset** | 60 square-piece puzzles; often reported as 7×10 or 10×15 grids with 64×64 patches | Reproducing classic square-puzzle metrics and papers | Canonical but unrealistic for physical irregular pieces. citeturn6search18turn8search12 |
| **Crossing Cuts** | Polygonal puzzles from arbitrary crossing cuts | Arbitrary-shape synthetic evaluation | Good midpoint between squares and real fragments. citeturn7search1turn7search15 |
| **RePAIR** | 1070 digitized fragments manually assembled into 117 coherent groups; 2D and 3D data with real erosion and missing pieces | Realistic benchmark for irregular, physical, damaged fragments | The highest-confidence real-world benchmark in this survey. citeturn35view1turn35view0 |
| **GAP** | Synthetic arbitrary-shape, eroded puzzle datasets learned from real archaeological fragment statistics | Stress-testing modern arbitrary-fragment solvers | Promising but currently a fresh 2026 preprint. citeturn14search7 |
| **PuzzleSolving-tool** | Piece generator + visualization/debugger | Synthetic data generation and solver debugging | Useful for large synthetic sweeps. citeturn18view1turn19view1 |
| **RePAIR 2DPuzzleSolving-tool** | Synthetic generator with rotation, smooth cuts, alpha masks, missing fragments, erosion, border variants | More realistic synthetic ablations | Particularly useful for robustness experiments. citeturn34view0 |
| **puzzle-image-segmentation dataset** | 5 puzzles, 93 training images, 22 validation images for segmentation | Training/validating foreground isolation | Small but directly relevant to image-based piece detection. citeturn16view7 |

If you do not yet have a real dataset, the best sequence is to start with **PuzzleSolving-tool** or the **RePAIR 2D generator**, then move to a small in-house captured dataset, and only then benchmark on **RePAIR** if your target problem truly includes arbitrary fragments or severe degradation. That progression gives you controllable ground truth early and a realistic stress test later. citeturn18view1turn34view0turn35view0

### Recommended workflow and indicative development effort

```mermaid
flowchart LR
    A[Prototype capture rig] --> B[Piece isolation]
    B --> C[Contour and corner extraction]
    C --> D[Pairwise compatibility scoring]
    D --> E[Global graph assembly]
    E --> F[Human review UI]
    F --> G[Live video tracking]
    G --> H[Production hardening and QA]
```

| Milestone | Scope | Indicative effort |
|---|---|---|
| Proof of concept | One top-down image, non-overlapping pieces, classical segmentation, visualization only | **Several days to 2 weeks** |
| Classical offline solver | Edge typing, color/texture scoring, graph assembly, tests on synthetic data | **3 to 6 weeks** |
| Robust image pipeline | Better calibration, failure handling, reference-image option, reproducible evaluation | **6 to 10 weeks** |
| ML-assisted piece detection | Labeled data, instance segmentation, clutter tolerance, deployment scripts | **2 to 4 months** |
| Live video assistant | Tracking, latency optimization, AR overlay, workspace calibration | **3 to 6 months** |
| Production-grade irregular-fragment system | Synthetic + real benchmark suite, human-in-the-loop QC, 3D or multi-view support, ops tooling | **6 to 12+ months** |

These effort estimates are my engineering judgment rather than a published benchmark. They are based on the visible scope of the open-source systems, the added complexity of segmentation training and calibration, and the fact that realistic datasets such as RePAIR still expose substantial unsolved difficulty even for recent methods. citeturn17view1turn16view4turn35view0

## Hardware, demos, products, risks, and accuracy improvements

A small amount of hardware goes a long way. The most cost-effective aids are a **fixed overhead mount**, **diffuser or lightbox**, **high-contrast matte background**, and **fiducials** for planar calibration. For per-piece capture, a **small turntable** is disproportionately useful because it regularizes pose and makes per-piece scanning reproducible; both Princeton’s Griphos system and RePAIR use turntables in higher-end acquisition pipelines. If you need stronger camera calibration or workspace pose estimation, OpenCV’s **ArUco** and **ChArUco** tooling is directly relevant. citeturn27view0turn35view0turn10search3turn10search7turn10search17

Real-time constraints should be interpreted narrowly. **Segmentation, tracking, and local candidate generation** can be brought close to real time on modern CPUs/GPUs, especially with fixed-camera geometry and constrained workspaces. **Exhaustive pairwise matching** and **global assembly**, however, still become expensive as piece count rises. Princeton’s archaeologist-assistant system noted that pairwise testing was fast but that large-scale reassembly remained significant because all possible pairs had to be examined; the square-puzzle literature likewise treats the problem as computationally hard. In practice, this means that “live assistant” systems are more realistic than “fully autonomous instant solver” systems for large free-piece puzzles. citeturn27view0turn29search8

### Relevant repos, demos, and public-facing systems

Among openly visible demos and project pages, the most relevant are **Zolver** with its video/demo materials, **jigsawlutioner** plus **jigsawlutioner-machine** for automated scanning ideas, **Andrew PTS’s browser demo**, **Princeton’s Griphos / virtual archaeologist** demonstration, and the RePAIR organization’s growing collection of puzzle-solving and robotics repositories. These are valuable less because they provide turnkey deployments, and more because they show viable interaction patterns, capture assumptions, and failure cases. citeturn17view1turn17view2turn4search16turn27view0turn16view8

### Commercial products

I did **not** find a mainstream commercial product that publicly positions itself as a turnkey solver for arbitrary **physical jigsaw puzzles from RGB imagery alone**. The commercial offerings most relevant to this problem are instead **capture and reconstruction tools**: **Agisoft Metashape** for photogrammetry, **RealityScan** for image-to-3D modeling, **Artec 3D / Artec Studio** for scanning software and hardware, and **Geomagic Freeform** for downstream 3D manipulation. In other words, the commercial market is much stronger on **digitization** than on **general puzzle assembly**. citeturn33search0turn33search10turn33search1turn33search8turn33search2

### Main risks and limitations

The most important limitations are consistent across papers and repositories. First, **ambiguous texture**: sky, foliage, large monochrome regions, and repeated patterns make local image compatibility weak. Second, **shape non-uniqueness**: some consumer puzzle manufacturers reuse or nearly reuse piece silhouettes, which can defeat shape-first systems; jigsawlutioner explicitly warns that results depend on manufacturer-specific side forms. Third, **capture noise**—shadows, glare, occlusion by hands, motion blur, and perspective distortion—destroys segmentation and corner stability. Fourth, **physical incompleteness**—missing pieces, erosion, torn edges, or pre-connected islands—breaks naïve global solvers. RePAIR’s benchmark exists in large part because modern baselines still struggle on these realistic cases. citeturn17view2turn35view0turn35view1

The best accuracy improvements are correspondingly concrete. Use **two-pass imaging** when possible: one silhouette-optimized pass and one texture pass. Add **workspace calibration** with fiducials. Fuse **shape, color, line continuity, and global consistency** rather than trusting a single cue. Generate **hard negatives synthetically** with missing pieces, erosion, and smooth irregular cuts. Keep a **human-review surface** in the loop so the system can surface top-k suggestions rather than silently committing to low-confidence placements. If your problem contains strong linear motifs, evaluate the **good continuation** approach from the ACCV 2024 relaxation-labeling work. If your problem contains arbitrary eroded fragments, use **RePAIR-like** synthetic or real data rather than only square-piece benchmarks. citeturn17view2turn16view4turn34view0turn35view0

### Open questions and limitations

Two gaps remain especially important. First, there is still a large realism gap between much of the historic square-puzzle literature and real-world arbitrary fragments, although RePAIR and newer polygonal/GAP-style datasets are narrowing it. Second, the public open-source ecosystem is still fragmented: there are many useful components, but very few polished, well-maintained, end-to-end systems for arbitrary physical jigsaw solving. If I had to prioritize one strategy for a new build, I would invest first in **capture discipline and synthetic robustness testing**, because both the literature and the repositories suggest that these two decisions dominate whether the solver becomes genuinely useful. citeturn35view0turn7search1turn14search7turn17view1turn17view2