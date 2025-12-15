
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image


import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import VGG16, ResNet50
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.optimizers import Adam

from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from sklearn.model_selection import train_test_split

import warnings
warnings.filterwarnings('ignore')




print(f"TensorFlow version: {tf.__version__}")
print(f"GPU Available: {tf.config.list_physical_devices('GPU')}")




base_dir = '/Users/feyzakaraoglu/Desktop/chest x/chest_xray'

train_dir = os.path.join(base_dir, 'train')
val_dir = os.path.join(base_dir, 'val')
test_dir = os.path.join(base_dir, 'test')


train_normal = os.path.join(train_dir, 'NORMAL')
train_pneumonia = os.path.join(train_dir, 'PNEUMONIA')
test_normal = os.path.join(test_dir, 'NORMAL')
test_pneumonia = os.path.join(test_dir, 'PNEUMONIA')



def count_images(directory):
    """Klasördeki görsel sayısını hesapla"""
    return len([f for f in os.listdir(directory) if f.endswith(('.jpg', '.jpeg', '.png'))])


print("=" * 60)
print("VERİ SETİ İSTATİSTİKLERİ")
print("=" * 60)
print(f"Eğitim - Normal: {count_images(train_normal)}")
print(f"Eğitim - Pneumonia: {count_images(train_pneumonia)}")
print(f"Test - Normal: {count_images(test_normal)}")
print(f"Test - Pneumonia: {count_images(test_pneumonia)}")
print(f"Toplam Eğitim: {count_images(train_normal) + count_images(train_pneumonia)}")
print(f"Toplam Test: {count_images(test_normal) + count_images(test_pneumonia)}")



def clean_corrupted_images(directory):
    """Bozuk görsel dosyalarını tespit et ve sil"""
    corrupted_files = []
    
    for root, dirs, files in os.walk(directory):
        for filename in files:
            if filename.endswith(('.jpg', '.jpeg', '.png')):
                filepath = os.path.join(root, filename)
                try:
                    img = Image.open(filepath)
                    img.verify()
                    img.close()
                except Exception as e:
                    print(f"❌ Bozuk dosya bulundu: {filepath}")
                    corrupted_files.append(filepath)
                    try:
                        os.remove(filepath)
                        print(f"   ✓ Silindi: {filename}")
                    except:
                        print(f"   ✗ Silinemedi: {filename}")
    
    return corrupted_files


print("\n" + "=" * 60)
print("BOZUK DOSYALAR KONTROL EDİLİYOR...")
print("=" * 60)

corrupted = clean_corrupted_images(base_dir)

if len(corrupted) > 0:
    print(f"\n⚠️ Toplam {len(corrupted)} bozuk dosya temizlendi.")
else:
    print("\n✓ Tüm dosyalar sağlıklı!")

def display_sample_images(directory, label, num_images=5):
    """Örnek görselleri göster"""
    all_images = [f for f in os.listdir(directory) if f.endswith(('.jpg', '.jpeg', '.png'))]
    
    plt.figure(figsize=(15, 3))
    displayed = 0
    
    for img_name in all_images:
        if displayed >= num_images:
            break
            
        img_path = os.path.join(directory, img_name)
        
        try:
            img = Image.open(img_path)
            img.verify()  
            img = Image.open(img_path)  
            
            plt.subplot(1, num_images, displayed + 1)
            plt.imshow(img, cmap='gray')
            plt.title(f'{label}\n{img.size}')
            plt.axis('off')
            
            displayed += 1
            
        except Exception as e:
            print(f"⚠️ Bozuk dosya atlandı: {img_name} - {str(e)}")
            continue
    
    plt.tight_layout()
    plt.savefig(f'sample_{label}.png', dpi=150, bbox_inches='tight')
    plt.show()

print("\nÖrnek Normal Akciğer Görselleri:")
display_sample_images(train_normal, 'NORMAL', 5)

print("\nÖrnek Pneumonia Görselleri:")
display_sample_images(train_pneumonia, 'PNEUMONIA', 5)


IMG_HEIGHT = 224
IMG_WIDTH = 224
BATCH_SIZE = 32


train_datagen = ImageDataGenerator(
    rescale=1./255,  
    rotation_range=20,  
    width_shift_range=0.2,  
    height_shift_range=0.2,  
    shear_range=0.2,  
    zoom_range=0.2,  
    horizontal_flip=True,  
    fill_mode='nearest'  
)


test_datagen = ImageDataGenerator(rescale=1./255)


train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode='binary', 
    shuffle=True,
    color_mode='rgb'
)

validation_generator = test_datagen.flow_from_directory(
    val_dir,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    shuffle=False,
    color_mode='rgb'
)

test_generator = test_datagen.flow_from_directory(
    test_dir,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    shuffle=False,
    color_mode='rgb'
)

print("\nSınıf etiketleri:", train_generator.class_indices)


def create_vgg16_model():
    """VGG16 tabanlı transfer learning modeli"""
    
    
    base_model = VGG16(
        weights='imagenet',
        include_top=False,  
        input_shape=(IMG_HEIGHT, IMG_WIDTH, 3)
    )
    
    
    base_model.trainable = False
    
    
    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dense(512, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(1, activation='sigmoid')  # Binary classification
    ])
    
    return model


model_vgg16 = create_vgg16_model()


print("\n" + "=" * 60)
print("MODEL MİMARİSİ")
print("=" * 60)
model_vgg16.summary()


print("\n" + "=" * 60)
print("MODEL DERLENİYOR...")
print("=" * 60)

model_vgg16.compile(
    optimizer=Adam(learning_rate=0.0001),
    loss='binary_crossentropy',
    metrics=['accuracy', 
             tf.keras.metrics.Precision(name='precision'),
             tf.keras.metrics.Recall(name='recall'),
             tf.keras.metrics.AUC(name='auc')]
)

print("✓ Model başarıyla derlendi!")


early_stop = EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True,
    verbose=1
)

# Learning Rate Reduction: Validation loss plateau'ya ulaşırsa öğrenme hızını azalt
reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=3,
    min_lr=1e-7,
    verbose=1
)

# Model Checkpoint: En iyi modeli kaydet
checkpoint = ModelCheckpoint(
    'best_pneumonia_model.keras',
    monitor='val_accuracy',
    save_best_only=True,
    mode='max',
    verbose=1
)

callbacks = [early_stop, reduce_lr, checkpoint]



EPOCHS = 20

print("\n" + "=" * 60)
print("MODEL EĞİTİMİ BAŞLIYOR...")
print("=" * 60)

history = model_vgg16.fit(
    train_generator,
    epochs=EPOCHS,
    validation_data=validation_generator,
    callbacks=callbacks,
    verbose=1
)

print("\nEğitim tamamlandı!")


def plot_training_history(history):
    """Eğitim ve validation metriklerini görselleştir"""
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
   
    axes[0, 0].plot(history.history['accuracy'], label='Train Accuracy')
    axes[0, 0].plot(history.history['val_accuracy'], label='Val Accuracy')
    axes[0, 0].set_title('Model Accuracy')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Accuracy')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    
    axes[0, 1].plot(history.history['loss'], label='Train Loss')
    axes[0, 1].plot(history.history['val_loss'], label='Val Loss')
    axes[0, 1].set_title('Model Loss')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Loss')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
 
    axes[1, 0].plot(history.history['precision'], label='Train Precision')
    axes[1, 0].plot(history.history['val_precision'], label='Val Precision')
    axes[1, 0].set_title('Model Precision')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Precision')
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    
   
    axes[1, 1].plot(history.history['recall'], label='Train Recall')
    axes[1, 1].plot(history.history['val_recall'], label='Val Recall')
    axes[1, 1].set_title('Model Recall')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Recall')
    axes[1, 1].legend()
    axes[1, 1].grid(True)
    
    plt.tight_layout()
    plt.savefig('training_history.png', dpi=150, bbox_inches='tight')
    plt.show()

plot_training_history(history)



print("\n" + "=" * 60)
print("TEST SETİ DEĞERLENDİRMESİ")
print("=" * 60)


test_loss, test_acc, test_precision, test_recall, test_auc = model_vgg16.evaluate(
    test_generator,
    verbose=1
)

print(f"\nTest Accuracy: {test_acc:.4f}")
print(f"Test Precision: {test_precision:.4f}")
print(f"Test Recall: {test_recall:.4f}")
print(f"Test AUC: {test_auc:.4f}")
print(f"Test Loss: {test_loss:.4f}")

f1_score = 2 * (test_precision * test_recall) / (test_precision + test_recall)
print(f"Test F1-Score: {f1_score:.4f}")


test_generator.reset()
y_pred_probs = model_vgg16.predict(test_generator, verbose=1)
y_pred = (y_pred_probs > 0.5).astype(int).flatten()
y_true = test_generator.classes


cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Normal', 'Pneumonia'],
            yticklabels=['Normal', 'Pneumonia'])
plt.title('Confusion Matrix')
plt.ylabel('Gerçek Etiket')
plt.xlabel('Tahmin Edilen Etiket')
plt.savefig('confusion_matrix.png', dpi=150, bbox_inches='tight')
plt.show()


class_names = ['Normal', 'Pneumonia']
print("\n" + "=" * 60)
print("CLASSIFICATION REPORT")
print("=" * 60)
print(classification_report(y_true, y_pred, target_names=class_names))


fpr, tpr, thresholds = roc_curve(y_true, y_pred_probs)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, 
         label=f'ROC curve (AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc="lower right")
plt.grid(True, alpha=0.3)
plt.savefig('roc_curve.png', dpi=150, bbox_inches='tight')
plt.show()


def show_misclassified_images(num_images=10):
    """Yanlış tahmin edilen görselleri göster"""
    
    test_generator.reset()
    misclassified_indices = np.where(y_pred != y_true)[0]
    
    if len(misclassified_indices) == 0:
        print("Tüm tahminler doğru!")
        return
    
  
    selected_indices = np.random.choice(misclassified_indices, 
                                       min(num_images, len(misclassified_indices)), 
                                       replace=False)
    
    plt.figure(figsize=(15, 3 * ((len(selected_indices) + 4) // 5)))
    
    for i, idx in enumerate(selected_indices):
     
        batch_idx = idx // BATCH_SIZE
        img_idx = idx % BATCH_SIZE
        
        test_generator.reset()
        for _ in range(batch_idx + 1):
            images, labels = next(test_generator)
        
        img = images[img_idx]
        true_label = 'Pneumonia' if y_true[idx] == 1 else 'Normal'
        pred_label = 'Pneumonia' if y_pred[idx] == 1 else 'Normal'
        confidence = y_pred_probs[idx][0] if y_pred[idx] == 1 else 1 - y_pred_probs[idx][0]
        
        plt.subplot((len(selected_indices) + 4) // 5, 5, i + 1)
        plt.imshow(img)
        plt.title(f'Gerçek: {true_label}\nTahmin: {pred_label}\n({confidence:.2%})', 
                 fontsize=9)
        plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('misclassified_examples.png', dpi=150, bbox_inches='tight')
    plt.show()

print("\nYanlış Sınıflandırılan Örnekler:")
show_misclassified_images(10)


model_vgg16.save('pneumonia_detection_final.keras')
print("\nModel 'pneumonia_detection_final.keras' olarak kaydedildi!")


model_vgg16.save_weights('pneumonia_model.weights.h5')
print("Model ağırlıkları 'pneumonia_model.weights.h5' olarak kaydedildi!")


def predict_pneumonia(image_path, model):
    """Tek bir görsel üzerinde pneumonia tahmini yap"""
    
  
    img = Image.open(image_path).convert('RGB')
    img = img.resize((IMG_HEIGHT, IMG_WIDTH))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    
  
    prediction = model.predict(img_array, verbose=0)[0][0]
    
    
    if prediction > 0.5:
        result = 'PNEUMONIA'
        confidence = prediction
    else:
        result = 'NORMAL'
        confidence = 1 - prediction
    
    
    plt.figure(figsize=(8, 6))
    plt.imshow(img)
    plt.title(f'Tahmin: {result}\nGüven: {confidence:.2%}', fontsize=14, fontweight='bold')
    plt.axis('off')
    plt.tight_layout()
    plt.show()
    
    return result, confidence


"""
# Test setinden bir görsel seç ve tahmin yap
test_image_path = os.path.join(test_pneumonia, os.listdir(test_pneumonia)[0])
result, confidence = predict_pneumonia(test_image_path, model_vgg16)
print(f"\nSonuç: {result} ({confidence:.2%} güven)")
"""




print("\n" + "=" * 60)
print("MODEL PERFORMANS ÖZETİ")
print("=" * 60)
print(f"Test Accuracy:  {test_acc:.4f}")
print(f"Test Precision: {test_precision:.4f}")
print(f"Test Recall:    {test_recall:.4f}")
print(f"Test F1-Score:  {f1_score:.4f}")
print(f"Test AUC:       {test_auc:.4f}")
print("=" * 60)
print("\n✓ Proje tamamlandı!")
print("✓ Model kaydedildi: pneumonia_detection_final.keras")
print("✓ Grafikler oluşturuldu")
print("\nŞimdi kendi chest X-ray görselleriniz üzerinde tahmin yapabilirsiniz!")