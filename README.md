# CUBITAL Vein Detection Stress Testing

For the COMP 3301 project we are investigating the [CUBITAL'S](https://github.com/EdwinTSalcedo/CUBITAL) robustness to see how/how much image quality affects vein detection in the NIR images that has been taken from people's forearms.

We are using the pretrained models from the cubital repo and testing how the segmentation prediction changes when the images presented to the model changes the results. The types of degradations that we are introducing to the images are: 
1. Gaussian Noise
2. Gaussian Blur
3. Contrast Reduction
4. Resolution Reduction
5. Motion Blur
# Our objective

Our original goal was to train our model but after some back and forth we decided not to go with that as it was out of the scope of the requirements of the project. We have now decided to focus on stress testing the existing model.

We want to have an understanding of which image degradations/degradations combo is going to cause the greatest decrease vein detection performance, How worse is the model is going to become when the degradation becomes stronger, Does the order of transformations affect the results?

## How are we going to approach this?
We will run the model on the clean images to establish a baseline, then we will apply the controlled degradations in to those same images and compare the resulting predictions against each other and the provided vein masks.

We are also trying to implement the degradation algorithms ourselves using NP and algorithms explained in our readings rather than using the opencv filters.
