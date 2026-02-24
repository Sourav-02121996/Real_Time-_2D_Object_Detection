/**
 * @file utilities.cpp
 * @brief Shared helper functions for embedding preprocessing and DNN inference.
 * @author Joseph Defendre
 * @author Sourav Das
 */
#include <cstdio>
#include <cstring>
#include "opencv2/opencv.hpp"
#include "opencv2/dnn.hpp"
#include "features.h"
#include "vision.h"

/**
 * @brief Runs the embedding network on a prepared object crop.
 * @param src Input image containing the object crop (8UC3 expected).
 * @param embedding Output row vector produced by network forward pass.
 * @param net Preloaded ResNet18 network.
 * @param debug Debug flag (non-zero prints embedding values).
 * @return Status code (0 for success).
 */
int getEmbedding( cv::Mat &src, cv::Mat &embedding, cv::dnn::Net &net, int debug ) {
  const int ORNet_size = 224; // expected network input size
  cv::Mat blob;
  cv::Mat resized;

  cv::resize( src, resized, cv::Size( ORNet_size, ORNet_size ) );
	
  cv::dnn::blobFromImage( resized, // input image
			  blob, // output array
			  (1.0/255.0) * (1/0.226), // scale factor
			  cv::Size( ORNet_size, ORNet_size ), // resize the image to this
			  cv::Scalar( 124, 116, 104),   // subtract mean prior to scaling
			  true, // swapRB
			  false,  // center crop after scaling short side to size
			  CV_32F ); // output depth/type

  net.setInput( blob );
  embedding = net.forward( "onnx_node!resnetv22_flatten0_reshape0" );

  if(debug) {
    std::cout << embedding << std::endl;
  }

  return(0);
}


/**
 * @brief Rotates and crops a region based on oriented bounding-box extents.
 * @param frame Input full frame.
 * @param embimage Output extracted and axis-aligned region image.
 * @param cx Region centroid x-coordinate.
 * @param cy Region centroid y-coordinate.
 * @param theta Region orientation angle in radians.
 * @param minE1 Minimum projection along primary axis.
 * @param maxE1 Maximum projection along primary axis.
 * @param minE2 Minimum projection along secondary axis.
 * @param maxE2 Maximum projection along secondary axis.
 * @param debug Debug flag (non-zero displays intermediate images and ROI info).
 * @return None.
 */
void prepEmbeddingImage( cv::Mat &frame, cv::Mat &embimage, int cx, int cy, float theta, float minE1, float maxE1, float minE2, float maxE2, int debug ) {
    
    // rotate the image to align the primary region with the x-axis
    cv::Mat rotatedImage;
    cv::Mat M;

    M = cv::getRotationMatrix2D( cv::Point2f( cx, cy ), -theta*180/M_PI, 1.0 );
    int largest = frame.cols > frame.rows ? frame.cols : frame.rows;
    largest = (int)(1.414 * largest);
    cv::warpAffine( frame, rotatedImage, M, cv::Size( largest, largest ) );

    if(debug) {
      cv::imshow( "rotated", rotatedImage );
    }

    int left = cx + (int)minE1;
    int top = cy - (int)maxE2;
    int width = (int)maxE1 - (int)minE1;
    int height = (int)maxE2 - (int)minE2;

    // bounds check the ROI
    if( left < 0 ) {
      width += left;
      left = 0;
    }
    if(top < 0 ) {
      height += top;
      top = 0;
    }
    if(left + width >= rotatedImage.cols) {
      width = (rotatedImage.cols-1) - left;
    }
    if(top + height >= rotatedImage.rows) {
      height = (rotatedImage.rows-1) - top;
    }

    if(debug) {
      printf("ROI box: %d %d %d %d\n", left, top, width, height );
    }

    // crop the image to the bounding box of the object
    cv::Rect  objroi( left, top, width, height);
    cv::rectangle( rotatedImage, cv::Point2d(objroi.x, objroi.y), cv::Point2d(objroi.x+objroi.width, objroi.y+objroi.height), 200, 4 );

    // extract the image and get the embedding of the original image
    cv::Mat extractedImage( rotatedImage, objroi );

    if(debug) {
      cv::imshow( "extracted", extractedImage );
    }
    
    extractedImage.copyTo(embimage);

    
    return;
}
