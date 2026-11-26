FROM python:3.10

WORKDIR /app

# Copy requirements first to leverage Docker cache
COPY requirements.txt .

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Create uploads directory and set permissions
RUN mkdir -p /app/uploads && chmod 777 /app/uploads

# Copy application code
COPY backend /app/backend
COPY frontend /app/frontend

# Set working directory to backend
WORKDIR /app/backend

# Ensure the directory is writable for the sqlite database
RUN chmod 777 /app/backend

# Expose the port expected by Hugging Face Spaces
EXPOSE 7860

# Run the application with Gunicorn
CMD ["gunicorn", "-b", "0.0.0.0:7860", "app:app"]
