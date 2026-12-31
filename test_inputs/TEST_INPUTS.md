# 10 Verified Test Inputs (Text + Images)

All 10 images are located in `test_inputs/images/` (copied from the local Kaggle datasets) and verified against the project's actual symptom and skin models.

| # | Image File | Animal | Breed | Age | Gender | Temp (°C) | Symptoms to Check | Expected Symptom Result | Expected Skin Image Result |
|---|---|---|---|---:|---|---:|---|---|---|
| 1 | `images/01_dog_demodicosis.jpg` | Dog | Labrador | 1.5 | Male | 38.6 | Hair Loss, Crusty / Scaly Skin, Itching, Skin Lesions / Rash, Redness | Canine Fungal / Mange Infection (65.1%) | Demodicosis (99.9%) |
| 2 | `images/02_dog_dermatitis.jpg` | Dog | Golden Retriever | 4.0 | Female | 38.5 | Itching, Redness, Skin Lesions / Rash, Hair Loss, Swelling | Canine Skin Allergy / Dermatitis (69.8%) | Dermatitis (94.3%) |
| 3 | `images/03_dog_fungal_infection.jpg` | Dog | Beagle | 3.0 | Male | 38.7 | Hair Loss, Crusty / Scaly Skin, Itching, Skin Lesions / Rash, Wounds / Sores | Canine Fungal / Mange Infection (73.1%) | Fungal Infections (93.8%) |
| 4 | `images/04_dog_healthy_skin_parvo_symptoms.jpg` | Dog | German Shepherd | 0.8 | Male | 39.8 | Vomiting, Diarrhea, Appetite Loss, Lethargy, Fever, Bleeding | Canine Parvovirus (86.7%) | Healthy (95.6%) |
| 5 | `images/05_dog_hypersensitivity.jpg` | Dog | Bulldog | 2.5 | Female | 38.4 | Itching, Redness, Skin Lesions / Rash, Swelling, Hair Loss | Canine Skin Allergy / Dermatitis (72.3%) | Hypersensitivity / Allergic Dermatitis (97.5%) |
| 6 | `images/06_dog_ringworm.jpg` | Dog | Mixed / Other | 1.2 | Female | 38.6 | Hair Loss, Crusty / Scaly Skin, Skin Lesions / Rash, Itching | Canine Fungal / Mange Infection (70.8%) | Ringworm (100.0%) |
| 7 | `images/07_cow_foot_and_mouth.jpg` | Cow | Holstein | 3.5 | Female | 40.3 | Lameness, Fever, Wounds / Sores, Appetite Loss, Swelling | Foot and Mouth Disease (81.5%) | Foot and Mouth Disease (100.0%) |
| 8 | `images/08_cow_healthy_skin_mastitis_symptoms.jpg` | Cow | Jersey | 5.0 | Female | 39.9 | Swelling, Redness, Fever, Appetite Loss, Lethargy | Bovine Mastitis (83.6%) | Healthy (98.9%) |
| 9 | `images/09_cow_lumpy_skin.jpg` | Cow | Brahman | 4.0 | Male | 40.4 | Skin Lesions / Rash, Swelling, Fever, Hair Loss, Nasal Discharge, Eye Discharge | Lumpy Skin Disease (88.3%) | Lumpy Skin Disease (100.0%) |
| 10 | `images/10_cat_ringworm_fallback.jpg` | Cat | Persian | 2.0 | Female | 38.7 | Hair Loss, Crusty / Scaly Skin, Itching, Skin Lesions / Rash, Redness | Feline Skin / Ringworm Infection (99.0%) | Ringworm (97.2%) *(shows species-coverage warning)* |

## Quick Notes
- Cases **1–6** cover all 6 Canine Dermatology classes (`EfficientNetV2-S`).
- Cases **7–9** cover all 3 Cattle Skin classes (`MobileNetV3-Large`).
- Cases **4** and **8** pair a **Healthy** skin photo with **internal/systemic** symptoms to exercise the combined-summary alert path.
- Case **10** uses `Cat` with a ringworm image to trigger and demonstrate the non-dog/non-cow species-coverage notice.
