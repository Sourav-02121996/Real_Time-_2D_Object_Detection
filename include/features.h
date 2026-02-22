/**
 * @file features.h
 * @brief Region feature extraction and visualization function declarations.
 * @author Joseph Defendre
 * @author Sourav Das
 */
#pragma once
#include "opencv2/opencv.hpp"
#include "opencv2/dnn.hpp"
#include "vision.h"

/**
 * @brief Computes hand-crafted shape features for a labeled region.
 * @param labeledImage Input CV_32SC1 label image.
 * @param binaryImage Input binary image used during segmentation.
 * @param region Region statistics describing the target label.
 * @return Populated feature descriptor for the specified region.
 */
FeatureVector computeFeatures(const cv::Mat &labeledImage, const cv::Mat &binaryImage, const RegionStats &region);

/**
 * @brief Draws the principal orientation axis and centroid marker for a region.
 * @param display Input/output BGR image where overlays are rendered.
 * @param region Region statistics with centroid location.
 * @param feat Feature descriptor containing orientation.
 * @param color Line and point color.
 * @return None.
 */
void drawAxis(cv::Mat &display, const RegionStats &region, const FeatureVector &feat, const cv::Scalar &color);

/**
 * @brief Draws the oriented bounding box for a region.
 * @param display Input/output BGR image where overlays are rendered.
 * @param region Region statistics with centroid location.
 * @param feat Feature descriptor with oriented projection extents.
 * @param color Bounding-box line color.
 * @return None.
 */
void drawOrientedBBox(cv::Mat &display, const RegionStats &region, const FeatureVector &feat, const cv::Scalar &color);

/**
 * @brief Extracts a binary mask corresponding to one label ID.
 * @param labeledImage Input CV_32SC1 label image.
 * @param label Region label to isolate.
 * @return Binary mask image where selected region pixels are 255.
 */
cv::Mat extractRegionMask(const cv::Mat &labeledImage, int label);

/**
 * @brief Runs the DNN forward pass and writes the resulting embedding.
 * @param src Input image resized and normalized inside the implementation.
 * @param embedding Output embedding row vector.
 * @param net Initialized DNN network.
 * @param debug Optional debug flag (non-zero enables verbose output).
 * @return Status code (0 for success).
 */
int getEmbedding(cv::Mat &src, cv::Mat &embedding, cv::dnn::Net &net, int debug = 0);

/**
 * @brief Extracts and rotates a region crop suitable for embedding inference.
 * @param frame Input frame containing the object.
 * @param embimage Output aligned object crop.
 * @param cx Region centroid x coordinate.
 * @param cy Region centroid y coordinate.
 * @param theta Region principal-axis orientation in radians.
 * @param minE1 Minimum projection along primary axis.
 * @param maxE1 Maximum projection along primary axis.
 * @param minE2 Minimum projection along secondary axis.
 * @param maxE2 Maximum projection along secondary axis.
 * @param debug Optional debug flag (non-zero enables visual debugging).
 * @return None.
 */
void prepEmbeddingImage(cv::Mat &frame, cv::Mat &embimage, int cx, int cy, float theta,
                        float minE1, float maxE1, float minE2, float maxE2, int debug = 0);
