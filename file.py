import numpy as np
import cv2
from PyEMD import EMD
import matplotlib.pyplot as plt
from pathlib import Path

class VideoEMDProcessor:
    """Apply Empirical Mode Decomposition to video frames."""
    
    def __init__(self, video_path: str):
        self.video_path = video_path
        self.emd = EMD()
        self.frames = []
        self.imfs_collection = []
        
    def extract_frames(self, max_frames: int = 100) -> list:
        """Extract frames from video."""
        cap = cv2.VideoCapture(self.video_path)
        frames = []
        
        while len(frames) < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            # Convert to grayscale for EMD processing
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            frames.append(gray)
        
        cap.release()
        self.frames = frames
        print(f"Extracted {len(frames)} frames")
        return frames
    
    def apply_spatial_emd(self, frame: np.ndarray, row_idx: int = None) -> dict:
        """Apply EMD to a single row of pixels in a frame."""
        if row_idx is None:
            row_idx = frame.shape[0] // 2  # Middle row
        
        signal = frame[row_idx, :].astype(float)
        
        try:
            imfs = self.emd.emd(signal)
            return {
                'original': signal,
                'imfs': imfs,
                'residue': signal - np.sum(imfs, axis=0)
            }
        except Exception as e:
            print(f"EMD failed: {e}")
            return None
    
    def apply_temporal_emd(self, pixel_coords: tuple = None) -> dict:
        """Apply EMD to pixel intensity over time."""
        if not self.frames:
            raise ValueError("No frames loaded. Call extract_frames() first.")
        
        if pixel_coords is None:
            # Use center pixel
            h, w = self.frames[0].shape
            pixel_coords = (h // 2, w // 2)
        
        # Extract temporal signal for the pixel
        temporal_signal = np.array([
            frame[pixel_coords[0], pixel_coords[1]] 
            for frame in self.frames
        ]).astype(float)
        
        try:
            imfs = self.emd.emd(temporal_signal)
            return {
                'original': temporal_signal,
                'imfs': imfs,
                'pixel_coords': pixel_coords,
                'n_imfs': imfs.shape[0]
            }
        except Exception as e:
            print(f"Temporal EMD failed: {e}")
            return None
    
    def visualize_emd_results(self, results: dict, title: str = "EMD Decomposition"):
        """Visualize the IMFs from EMD."""
        if results is None:
            return
        
        imfs = results['imfs']
        n_imfs = imfs.shape[0]
        
        fig, axes = plt.subplots(n_imfs + 1, 1, figsize=(12, 2 * (n_imfs + 1)))
        
        # Plot original signal
        axes[0].plot(results['original'], 'b-', linewidth=0.8)
        axes[0].set_title(f'{title} - Original Signal')
        axes[0].set_ylabel('Amplitude')
        
        # Plot each IMF
        for i, imf in enumerate(imfs):
            axes[i + 1].plot(imf, 'g-', linewidth=0.8)
            axes[i + 1].set_title(f'IMF {i + 1}')
            axes[i + 1].set_ylabel('Amplitude')
        
        axes[-1].set_xlabel('Sample Index')
        plt.tight_layout()
        plt.savefig('emd_decomposition.png', dpi=150)
        plt.show()
        
    def generate_imf_frames(self, output_dir: str = "emd_output"):
        """Generate video frames showing EMD process for each frame."""
        Path(output_dir).mkdir(exist_ok=True)
        
        for idx, frame in enumerate(self.frames):
            results = self.apply_spatial_emd(frame)
            
            if results is None:
                continue
            
            imfs = results['imfs']
            n_imfs = min(imfs.shape[0], 5)  # Limit to 5 IMFs
            
            # Create visualization
            fig, axes = plt.subplots(n_imfs + 2, 1, figsize=(10, 8))
            
            # Show original frame
            axes[0].imshow(frame, cmap='gray')
            axes[0].set_title(f'Frame {idx + 1}')
            axes[0].axis('off')
            
            # Show original row signal
            axes[1].plot(results['original'], 'b-', linewidth=0.5)
            axes[1].set_title('Original Row Signal')
            
            # Show IMFs
            for i in range(n_imfs):
                axes[i + 2].plot(imfs[i], 'g-', linewidth=0.5)
                axes[i + 2].set_title(f'IMF {i + 1}')
            
            plt.tight_layout()
            plt.savefig(f'{output_dir}/frame_{idx:04d}.png', dpi=100)
            plt.close()
            
            if idx % 10 == 0:
                print(f"Processed frame {idx + 1}/{len(self.frames)}")
        
        print(f"EMD frames saved to '{output_dir}/'")


# === USAGE EXAMPLE ===
if __name__ == "__main__":
    # Replace with your video path
    VIDEO_PATH = "your_video.mp4"
    
    # Initialize processor
    processor = VideoEMDProcessor(VIDEO_PATH)
    
    # Step 1: Extract frames
    frames = processor.extract_frames(max_frames=50)
    
    # Step 2: Apply Spatial EMD to first frame
    print("\n--- Spatial EMD (single frame) ---")
    spatial_results = processor.apply_spatial_emd(frames[0])
    processor.visualize_emd_results(spatial_results, "Spatial EMD")
    
    # Step 3: Apply Temporal EMD across frames
    print("\n--- Temporal EMD (pixel over time) ---")
    temporal_results = processor.apply_temporal_emd()
    processor.visualize_emd_results(temporal_results, "Temporal EMD")
    
    # Step 4: Generate EMD visualization frames
    print("\n--- Generating EMD frame sequence ---")
    processor.generate_imf_frames(output_dir="emd_frames")
