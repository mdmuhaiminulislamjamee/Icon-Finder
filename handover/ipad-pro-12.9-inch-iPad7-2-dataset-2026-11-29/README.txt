YouTube dataset for iPad Pro 12.9-inch (2nd generation), iPad7,2
Exported 29 November 2026. Device key: ios-75a02bc41719d3e6fcf324d0

Long videos: 34 approved/reviewed, 0 awaiting review.
Shorts: 26 approved/reviewed, 0 awaiting review.

reviewed/images and reviewed/labels contain the original PNGs and matching
YOLO labels. full_video means Long videos and short_video means Shorts.
Each label row is class_id center_x center_y width height, normalized by the
original image dimensions. An empty reviewed label file is an approved image
with zero saved boxes. The annotations folders contain pixel-level JSON with
the capture state and other metadata. The class map uses the existing
43-class dashboard order. class_coverage.csv shows which classes occur here.

needs_review contains the remaining images and their saved annotation drafts
or raw proposals. Finish reviewing those before using them as ground truth.
Use the reviewed subset when merging this device into the training dataset.
Assign train, validation and test splits at the combined dataset level and
keep captures from the same video or ad in the same split.

previews contains annotated JPEG copies, plus a category overview and a
preview index. The PNGs under the images folders are the ML inputs.
manifest.csv links every capture to its image, annotation JSON and YOLO label
where available. Capture-state metadata is preserved from the dashboard.
The Play/Pause fields describe the saved boxes. Fullscreen, theme and URL
are marked unknown or left blank where the capture metadata lacks a value.
SHA256SUMS.txt lists the checksums of the package contents.
