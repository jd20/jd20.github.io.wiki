# Installing TensorFlow on AWS from scratch

### Overview

These steps are based on the [Install Caffe on EC2 from scratch](https://github.com/BVLC/caffe/wiki/Install-Caffe-on-EC2-from-scratch-(Ubuntu,-CUDA-7,-cuDNN-3)) tutorial, modified for TensorFlow. This guide has been tested using both g2.2xlarge and g2.8xlarge instances, using Ubuntu 14.04. (Last tested Jun 2016)

Keywords: AWS, GPU, amazon, tensorflow, install, how, to

### Create an Ubuntu Instance

This guide may also work for standard desktop Ubuntu installations.

Start up an Amazon GPU instance (g2.2xlarge or g2.8xlarge), using Ubuntu 64 bit (HVM) and **NOT** Amazon's AMI. The standard instance store settings can be used (root device EBS, 8 GiB). After running the guide, there will be about 6.4GiB in use.

#### Installing the NVIDIA Drivers
First, setup a directory for the nVidia installers.
```Shell
mkdir nvidia
```

Download the following installers from the nVidia website into the directory you just created.
```Shell
NVIDIA-Linux-x86_64-367.27.run
cuda-repo-ubuntu1404_7.5-18_amd64.deb
cudnn-7.0-linux-x64-v4.0-prod.tgz
```

You may want to check that you have a supported GPU first, before doing anything.
```Shell
lspci | grep -i nvidia
```

First things first, let's make sure things are up-to-date.
```Shell
sudo apt-get update && sudo apt-get upgrade
sudo apt-get install build-essential
```

Then update the linux image to be compatible with NVIDIA's drivers:
```Shell
sudo apt-get install linux-image-extra-virtual
```

We now need to disable nouveau since it conflicts with NVIDIA's kernel module:
```Shell
sudo vi /etc/modprobe.d/blacklist-nouveau.conf
```

And add the following lines to this file:
```Shell
blacklist nouveau
blacklist lbm-nouveau
options nouveau modeset=0
alias nouveau off
alias lbm-nouveau off
```

Back in the terminal/shell, execute the commands:
```Shell
echo options nouveau modeset=0 | sudo tee -a /etc/modprobe.d/nouveau-kms.conf
sudo update-initramfs -u
sudo reboot
```

After the reboot is complete, we have a few more steps:
```Shell
sudo apt-get install linux-source
sudo apt-get install linux-headers-`uname -r`
```

Now we can finally install the driver:
```Shell
cd nvidia
sudo sh NVIDIA-Linux-x86_64-367.27.run
```

1. Accept the license agreement.
2. If you see: "nvidia-installer was forced to guess the X library path '/usr/lib' and X module path ..." go ahead and click OK.
3. If you see "The CC version check failed" then click "Ignore CC version check".
4. It may warn that 32-bit libraries cannot be installed, that is OK.
5. It may ask you about running nvidia-xconfig to update your X configuration file, you can select No.
6. Run `nvidia-smi` to view the installed GPUs.

#### Installing CUDA
Before installing CUDA, be sure to add the nVidia kernel module, and re-install build-essential (just in case).
```Shell
sudo modprobe nvidia
sudo apt-get install build-essential
```

Now we can install CUDA (in this case, I'm using the network package):
```Shell
sudo dpkg -i cuda-repo-ubuntu1404_7.5-18_amd64.deb
sudo apt-get update
sudo apt-get install cuda
sudo reboot
```

Next, open up ~/.bashrc or ~/.bash_profile, and add the following lines:
```Shell
export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
export CUDA_HOME=/usr/local/cuda
```
Remember to run `source ~/.bashrc` or `source ~/.bash_profile` afterwards.

#### Installing cuDNN
Now, we'll install cuDNN from the tgz downloaded earlier, and copy files into the necessary places for TensorFlow:
```Shell
tar xvzf cudnn-7.5-linux-x64-v4.tgz
sudo cp cuda/include/cudnn.h /usr/local/cuda/include
sudo cp cuda/lib64/libcudnn* /usr/local/cuda/lib64
sudo chmod a+r /usr/local/cuda/include/cudnn.h /usr/local/cuda/lib64/libcudnn*
```

#### Installing TensorFlow
First, we need the latest and greatest Python packages. Ubuntu 14.04 already comes with Python 3.4, so I'll keep things simple and use PIP to install TensorFlow for that version of Python. Optionally, you could upgrade to a newer version of Python, and use a different method like virtualenv, in which case the steps will be a little different.
```Shell
sudo apt-get install python3-pip python3-dev
```

Now, we can install TensorFlow for Ubuntu 64-bit, GPU enabled, Python 3.4:
```Shell
sudo pip3 install --upgrade https://storage.googleapis.com/tensorflow/linux/gpu/tensorflow-0.9.0-cp34-cp34m-linux_x86_64.whl
```

Finally, let's test things out with a simple training example, that will print out GPU placement information. If all goes well, you should see TensorFlow detect your GPU(s), and no errors should occur.
```Python
import tensorflow as tf
# Creates a graph.
a = tf.constant([1.0, 2.0, 3.0, 4.0, 5.0,
b = tf.constant([1.0, 2.0, 3.0, 4.0, 5.0,
c = tf.matmul(a, b)
# Creates a session with log_device_place
sess = tf.Session(config=tf.ConfigProto(l
# Runs the op.
print(sess.run(c))
```
