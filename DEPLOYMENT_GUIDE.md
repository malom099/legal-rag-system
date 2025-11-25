# HuggingFace Spaces Deployment Guide

## Quick Deployment Steps

### 1. Create HuggingFace Space

1. Go to https://huggingface.co/spaces
2. Click "Create new Space"
3. Fill in details:
   - **Space name**: `legal-rag-system` (or your choice)
   - **License**: MIT
   - **SDK**: Gradio
   - **Python version**: 3.11
   - **Visibility**: Public
4. Click "Create Space"

### 2. Prepare Files

Rename these files for HuggingFace:

```bash
# The main application file MUST be named app.py
legal_rag_system_deployment.py  →  app.py

# The deployment README should be the main README
README_DEPLOYMENT.md  →  README.md
```

### 3. Upload Required Files

Upload to your Space:
- ✅ `app.py` (renamed from legal_rag_system_deployment.py)
- ✅ `requirements.txt`
- ✅ `README.md` (renamed from README_DEPLOYMENT.md)

**Optional (for faster first-time user experience):**
- Upload pre-built `chroma_legal_db/` folder
- This lets users skip the 5-10 minute index building step

### 4. Files Tab Structure

```
your-space/
├── app.py                    # Main application
├── requirements.txt          # Dependencies
├── README.md                 # Documentation
└── chroma_legal_db/          # Optional: pre-built index
    └── legal_mvp_collection/
```

### 5. Verify Deployment

1. Wait for Space to build (2-5 minutes)
2. Check build logs for errors
3. Once ready, test the interface:
   - Enter API keys in Setup tab
   - Try initializing system
   - Test a query

## Requirements.txt Check

Make sure your `requirements.txt` includes:

```txt
llama-index
llama-index-vector-stores-chroma
llama-index-embeddings-openai
llama-index-llms-openai
llama-index-postprocessor-cohere-rerank
chromadb
datasets
gradio
python-dotenv
tqdm
```

## Space Configuration (Optional)

In your Space settings, you can:
- Set hardware: CPU (free) or GPU (paid, not needed)
- Set persistent storage: Enable for saving user data
- Configure secrets: Not needed (users provide API keys)

## Pre-building the Index (Recommended)

To provide instant access for users:

### Local Setup:
```bash
# 1. Run locally with your API keys
python legal_rag_system_deployment.py

# 2. In the UI, build the index
# This creates chroma_legal_db/ folder

# 3. Upload chroma_legal_db/ to your Space
# Users can now skip the build step!
```

### Benefits:
- Users don't wait 5-10 minutes
- Lower initial API costs for users
- Better first-time experience

### Note:
The index is ~500MB. HuggingFace Spaces supports this size.

## Testing Checklist

After deployment, test:
- [ ] Space loads without errors
- [ ] Setup tab accepts API keys
- [ ] Initialize System works (with pre-built index)
- [ ] Or Build Index works (if no pre-built index)
- [ ] Query Mode returns results
- [ ] Chat Mode works
- [ ] Sources display correctly
- [ ] Evaluation runs (when enabled)
- [ ] About tab shows correct info

## Common Issues

### Build fails
- Check requirements.txt for typos
- Verify Python version is 3.11
- Check build logs for specific errors

### App won't start
- Ensure app.py exists (not legal_rag_system_deployment.py)
- Check that main() function runs on __name__ == "__main__"
- Review runtime logs

### Gradio errors
- Verify Gradio version in requirements.txt
- Check that interface.launch() is called
- Make sure port isn't hardcoded (HF uses dynamic ports)

## Public URL

Once deployed, your Space will be at:
```
https://huggingface.co/spaces/YOUR_USERNAME/legal-rag-system
```

Share this link in your README.md!

## Updates After Deployment

To update your Space:
1. Edit files locally
2. Upload to Space (or use git push if using repo)
3. Space automatically rebuilds
4. Changes go live in 2-5 minutes

## Final Steps

1. Update README.md with your Space URL
2. Test thoroughly with different API keys
3. Add example screenshots (optional)
4. Share with course instructors for certification!

---

**Ready to deploy?** Follow the steps above and you'll have a live Space in < 10 minutes! 🚀
