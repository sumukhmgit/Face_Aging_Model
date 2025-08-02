import os
import shutil
from argparse import ArgumentParser
from PIL import Image

def parse_args():
    parser = ArgumentParser(description="Preprocess UTKFace into two age domains for CycleGAN training")
    parser.add_argument('--data_dir', type=str, default='data/UTKFace',
                        help='Path to the UTKFace images directory')
    parser.add_argument('--output_dir', type=str, default='data/processed',
                        help='Directory where processed images will be saved')
    parser.add_argument('--min_age_A', type=int, default=18, help='Minimum age for domain A (young)')
    parser.add_argument('--max_age_A', type=int, default=28, help='Maximum age for domain A (young)')
    parser.add_argument('--min_age_B', type=int, default=40, help='Minimum age for domain B (older)')
    parser.add_argument('--max_age_B', type=int, default=120, help='Maximum age for domain B (older)')
    parser.add_argument('--img_size', type=int, default=256, help='Resize all images to this size (square)')
    return parser.parse_args()

def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # Collect all jpg/jpeg/png files
    image_files = [f for f in os.listdir(args.data_dir) 
                   if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    print(f"Found {len(image_files)} images in {args.data_dir}")

    # Parse ages from filenames (assuming format age_gender_race_date.jpg)
    ages = []
    for f in image_files:
        try:
            age = int(f.split('_')[0])
            ages.append((f, age))
        except:
            # skip files that don't follow naming convention
            continue

    # Split into domains based on age ranges
    domainA = [f for f, age in ages if args.min_age_A <= age <= args.max_age_A]
    domainB = [f for f, age in ages if args.min_age_B <= age <= args.max_age_B]

    # Balance the domains
    N = min(len(domainA), len(domainB))
    domainA = sorted(domainA)[:N]
    domainB = sorted(domainB)[:N]
    print(f"Domain A (ages {args.min_age_A}-{args.max_age_A}): {len(domainA)} images")
    print(f"Domain B (ages {args.min_age_B}-{args.max_age_B}): {len(domainB)} images")

    # Create output subdirectories
    trainA_dir = os.path.join(args.output_dir, 'trainA')
    trainB_dir = os.path.join(args.output_dir, 'trainB')
    os.makedirs(trainA_dir, exist_ok=True)
    os.makedirs(trainB_dir, exist_ok=True)

    # Copy and resize files into output directories
    for fname in domainA:
        src_path = os.path.join(args.data_dir, fname)
        dest_path = os.path.join(trainA_dir, fname)
        with Image.open(src_path) as img:
            img = img.convert('RGB')
            img = img.resize((args.img_size, args.img_size), Image.ANTIALIAS)
            img.save(dest_path)
    for fname in domainB:
        src_path = os.path.join(args.data_dir, fname)
        dest_path = os.path.join(trainB_dir, fname)
        with Image.open(src_path) as img:
            img = img.convert('RGB')
            img = img.resize((args.img_size, args.img_size), Image.ANTIALIAS)
            img.save(dest_path)

    print(f"Finished processing and saving images to {args.output_dir}")

if __name__ == '__main__':
    main()
