

#from huggingface_hub import login, upload_folder

# (optional) Login with your Hugging Face credentials
#login()

# Push your model files
#upload_folder(folder_path="C:/Users/amehl/OneDrive/Desktop/FNOL_jupyter/models/", repo_id="Ameh55/FNOL_Ultimate_Claim_model", repo_type="model")


from huggingface_hub import login, upload_folder

# (optional) Login with your Hugging Face credentials
login()

# Push your model files
upload_folder(folder_path="C:/Users/amehl/OneDrive/Desktop/FNOL_jupyter/models/", repo_id="Ameh55/Insurance_claim_cost", repo_type="model")
