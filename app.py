import cv2
import numpy as np
from segment_anything import sam_model_registry, SamPredictor
import matplotlib.pyplot as plt
from PIL import Image
import torch
import logging

# Configure logging
logging.basicConfig(level=logging.DEBUG, 
                   format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def load_sam_model(checkpoint="sam_vit_h_4b8939.pth"):
    # Load the SAM model
    logger.debug(f"Loading SAM model from checkpoint: {checkpoint}")
    try:
        sam = sam_model_registry["vit_h"](checkpoint=checkpoint)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Using device: {device}")
        sam.to(device=device)
        predictor = SamPredictor(sam)
        logger.debug("SAM model loaded successfully")
        return predictor
    except Exception as e:
        logger.error(f"Error loading SAM model: {str(e)}")
        raise

def get_single_floor_point(event, x, y, flags, param):
    # Get single point for floor detection
    if event == cv2.EVENT_LBUTTONDOWN:
        param['point'] = [x, y]
        logger.debug(f"Floor point selected at: ({x}, {y})")
        cv2.circle(param['image'], (x, y), 5, (255, 0, 0), -1)
        cv2.imshow('Select Floor Point', param['image'])

def get_four_corners(event, x, y, flags, param):
    # Get all four corner points for rug placement
    if event == cv2.EVENT_LBUTTONDOWN:
        if len(param['points']) < 4:
            param['points'].append([x, y])
            logger.debug(f"Corner point {len(param['points'])} selected at: ({x}, {y})")
            cv2.circle(param['image'], (x, y), 5, (0, 255, 0), -1)
            
            if len(param['points']) >= 2:
                pts = param['points']
                cv2.line(param['image'], tuple(pts[-2]), tuple(pts[-1]), (0, 255, 0), 2)
            
            if len(param['points']) == 4:
                cv2.line(param['image'], tuple(pts[0]), tuple(pts[3]), (0, 255, 0), 2)
            
            instruction_text = f"Select corner {len(param['points']) + 1}/4: "
            if len(param['points']) == 0:
                instruction_text += "top-left"
            elif len(param['points']) == 1:
                instruction_text += "top-right"
            elif len(param['points']) == 2:
                instruction_text += "bottom-right"
            elif len(param['points']) == 3:
                instruction_text += "bottom-left"

            temp_img = param['image'].copy()
            cv2.putText(temp_img, instruction_text, 
                    (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            cv2.imshow('Select Four Corners', temp_img)


def adjust_lighting(rug_image, floor_mask, room_image):
    # Adjust rug lighting based on floor area
    try:
        # Get average lighting of floor area
        floor_area = cv2.bitwise_and(room_image, room_image, mask=floor_mask.astype(np.uint8))
        floor_brightness = np.mean(cv2.cvtColor(floor_area, cv2.COLOR_RGB2LAB)[:,:,0])
        
        rug_lab = cv2.cvtColor(rug_image, cv2.COLOR_RGB2LAB)
        rug_lab[:,:,0] = np.clip(rug_lab[:,:,0] * (floor_brightness / np.mean(rug_lab[:,:,0])), 0, 255)
        return cv2.cvtColor(rug_lab, cv2.COLOR_LAB2RGB)
    except Exception as e:
        logger.error(f"Error adjusting lighting: {str(e)}")
        return rug_image

def place_rug(room_image_path, rug_image_path):
    logger.info("Starting rug placement process")
    

    try:
        logger.debug(f"Loading room image from: {room_image_path}")
        room_image = cv2.imread(room_image_path)
        if room_image is None:
            raise ValueError("Failed to load room image")
        room_image = cv2.cvtColor(room_image, cv2.COLOR_BGR2RGB)
        logger.debug(f"Room image shape: {room_image.shape}")

        logger.debug(f"Loading rug image from: {rug_image_path}")
        rug_image = cv2.imread(rug_image_path)
        if rug_image is None:
            raise ValueError("Failed to load rug image")
        rug_image = cv2.cvtColor(rug_image, cv2.COLOR_BGR2RGB)
        logger.debug(f"Rug image shape: {rug_image.shape}")
    except Exception as e:
        logger.error(f"Error loading images: {str(e)}")
        raise

    
    try:
        predictor = load_sam_model()
        logger.debug("Setting image for SAM predictor")
        predictor.set_image(room_image)
    except Exception as e:
        logger.error(f"Error initializing SAM: {str(e)}")
        raise
    
    # Step 1: Get floor point for segmentation
    floor_point_data = {
        'point': None,
        'image': room_image.copy()
    }
    
    logger.info("Please select a point on the floor for segmentation")
    cv2.imshow('Select Floor Point', floor_point_data['image'])
    cv2.setMouseCallback('Select Floor Point', get_single_floor_point, floor_point_data)
    
    while floor_point_data['point'] is None:
        if cv2.waitKey(1) & 0xFF == 27:  # ESC to exit
            cv2.destroyAllWindows()
            return
    
    cv2.destroyAllWindows()
    
    # Step 2: Get SAM prediction for floor
    try:
        logger.debug("Generating SAM prediction for floor")
        input_point = np.array([floor_point_data['point']])
        input_label = np.array([1])
        
        masks, scores, _ = predictor.predict(
            point_coords=input_point,
            point_labels=input_label,
            multimask_output=False
        )
        logger.debug(f"SAM prediction scores: {scores}")
        floor_mask = masks[0]
    except Exception as e:
        logger.error(f"Error in SAM prediction: {str(e)}")
        raise
    
    # Step 3: Get four corner points for rug placement
    corner_data = {
        'points': [],
        'image': room_image.copy()
    }
    
    logger.info("Please select four corners of the rug in order: top-left, top-right, bottom-right, bottom-left")
    cv2.putText(corner_data['image'], "Select corner 1/4: top-left", 
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.imshow('Select Four Corners', corner_data['image'])
    cv2.setMouseCallback('Select Four Corners', get_four_corners, corner_data)
    
    while len(corner_data['points']) < 4:
        if cv2.waitKey(1) & 0xFF == 27:  # ESC to exit
            cv2.destroyAllWindows()
            return
            
    cv2.destroyAllWindows()

    # Step 4: Use the four corners directly
    try:
        corners = np.array(corner_data['points'], dtype=np.float32)
        logger.debug(f"Selected four corners: \n{corners}")
    except Exception as e:
        logger.error(f"Error processing corners: {str(e)}")
        raise
    
    # Step 5: Apply perspective transform
    try:
        rug_h, rug_w = rug_image.shape[:2]
        src_points = np.array([[0, 0], [rug_w, 0], [rug_w, rug_h], [0, rug_h]], dtype=np.float32)
        transform_matrix = cv2.getPerspectiveTransform(src_points, corners)
        logger.debug("Perspective transform matrix calculated")
        
        warped_rug = cv2.warpPerspective(rug_image, transform_matrix, (room_image.shape[1], room_image.shape[0]))
        logger.debug(f"Warped rug shape: {warped_rug.shape}")
        
        warped_mask = cv2.warpPerspective(np.ones_like(rug_image), transform_matrix, (room_image.shape[1], room_image.shape[0]))
    except Exception as e:
        logger.error(f"Error in perspective transform: {str(e)}")
        raise
    
    # Step 6: Apply lighting adjustment and combine images
    try:
        
        warped_rug = adjust_lighting(warped_rug, floor_mask, room_image)
    
        warped_mask_bool = warped_mask[:,:,0] > 0  
        final_mask = warped_mask_bool & floor_mask
        
        final_mask_3d = np.expand_dims(final_mask, axis=2) 
        final_mask_3d = np.repeat(final_mask_3d, 3, axis=2) 
        
        # Combine images
        result = room_image.copy()
        result[final_mask_3d] = warped_rug[final_mask_3d]
        logger.debug("Images combined successfully with lighting adjustment")
    except Exception as e:
        logger.error(f"Error combining images: {str(e)}")
        raise
    
    try:
        plt.figure(figsize=(15, 5))
        plt.subplot(131)
        plt.imshow(room_image)
        plt.title('Original Room')
        plt.axis('off')
        
        plt.subplot(132)
        plt.imshow(floor_mask)
        plt.title('Floor Mask')
        plt.axis('off')
        
        plt.subplot(133)
        plt.imshow(result)
        plt.title('Rug Placed')
        plt.axis('off')

        plt.savefig('images/result5.jpg')
        logger.info("Result saved as 'images/result5.jpg'")
        plt.show()
    except Exception as e:
        logger.error(f"Error saving or displaying result: {str(e)}")
        raise

if __name__ == "__main__":
    try:
        room_image_path = "images/DiningRoom1.jpeg"
        rug_image_path = "images/rug3.jpg"
        logger.info("Starting application")
        place_rug(room_image_path, rug_image_path)
        logger.info("Application completed successfully")
    except Exception as e:
        logger.error(f"Application failed: {str(e)}")