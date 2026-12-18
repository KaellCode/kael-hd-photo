const MODEL_URL="https://huggingface.co/Heliosoph/realesrgan-onnx/resolve/main/realesr-general-x4v3.onnx";
const MODEL_HASH="09b757accd747d7e423c1d352b3e8f23e77cc5742d04bae958d4eb8082b76fa4";
const TILE=128;

const photo=document.querySelector("#photo");
const preview=document.querySelector("#preview");
const enhance=document.querySelector("#enhance");
const status=document.querySelector("#status");
const download=document.querySelector("#download");

let selectedFile=null;
let scale=2;
let session=null;
let busy=false;

document.querySelectorAll(".opt").forEach(button=>{
 button.addEventListener("click",()=>{
  if(busy)return;
  document.querySelectorAll(".opt").forEach(x=>x.classList.remove("active"));
  button.classList.add("active");
  scale=Number(button.dataset.scale);
 });
});

photo.addEventListener("change",()=>{
 const file=photo.files[0];
 if(!file)return;

 if(!["image/jpeg","image/png","image/webp"].includes(file.type)){
  status.textContent="Format foto tidak didukung.";
  return;
 }

 if(file.size>12*1024*1024){
  status.textContent="Ukuran foto maksimal 12 MB.";
  return;
 }

 selectedFile=file;
 preview.src=URL.createObjectURL(file);
 preview.style.display="block";
 download.style.display="none";
 enhance.disabled=false;
 status.textContent="Foto siap diproses.";
});

async function loadModel(){
 if(session)return session;

 status.textContent="Mengunduh model AI...";

 ort.env.wasm.numThreads=1;
 ort.env.wasm.wasmPaths="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/";

 const response=await fetch(MODEL_URL);
 if(!response.ok)throw Error("Gagal mengunduh model.");

 const buffer=await response.arrayBuffer();
 const digest=await crypto.subtle.digest("SHA-256",buffer);
 const hash=[...new Uint8Array(digest)]
  .map(x=>x.toString(16).padStart(2,"0")).join("");

 if(hash!==MODEL_HASH)throw Error("Verifikasi model gagal.");

 session=await ort.InferenceSession.create(buffer,{
  executionProviders:["wasm"]
 });

 return session;
}

function positions(length){
 const result=[];
 for(let p=0;;p+=TILE){
  result.push(p);
  if(p+TILE>=length)break;
 }
 return result;
}

async function upscale(image){
 const width=image.width;
 const height=image.height;

 if(width*height>1000000){
  throw Error("Maksimal 1 MP untuk pengujian awal.");
 }

 const inputCanvas=document.createElement("canvas");
 inputCanvas.width=width;
 inputCanvas.height=height;

 const inputContext=inputCanvas.getContext("2d",{willReadFrequently:true});
 inputContext.drawImage(image,0,0);

 const outputWidth=width*4;
 const outputHeight=height*4;

 const outputCanvas=document.createElement("canvas");
 outputCanvas.width=outputWidth;
 outputCanvas.height=outputHeight;

 const outputContext=outputCanvas.getContext("2d");
 const outputData=outputContext.createImageData(outputWidth,outputHeight);

 const patch=document.createElement("canvas");
 patch.width=TILE;
 patch.height=TILE;

 const patchContext=patch.getContext("2d",{willReadFrequently:true});

 const xs=positions(width);
 const ys=positions(height);
 const total=xs.length*ys.length;
 let completed=0;

 const inputName=session.inputNames[0];
 const outputName=session.outputNames[0];
 const n=TILE*TILE;
 const plane=TILE*TILE*16;

 for(const y of ys){
  for(const x of xs){
   patchContext.clearRect(0,0,TILE,TILE);

   const cropWidth=Math.min(TILE,width-x);
   const cropHeight=Math.min(TILE,height-y);

   patchContext.drawImage(
    inputCanvas,x,y,cropWidth,cropHeight,
    0,0,cropWidth,cropHeight
   );

   const pixels=patchContext.getImageData(0,0,TILE,TILE).data;
   const tensor=new Float32Array(3*n);

   for(let i=0;i<n;i++){
    tensor[i]=pixels[i*4]/255;
    tensor[n+i]=pixels[i*4+1]/255;
    tensor[2*n+i]=pixels[i*4+2]/255;
   }

   const feeds={};
   feeds[inputName]=new ort.Tensor("float32",tensor,[1,3,TILE,TILE]);

   const result=await session.run(feeds);
   const values=result[outputName].data;
   const outSize=TILE*4;

   for(let py=0;py<cropHeight*4;py++){
    for(let px=0;px<cropWidth*4;px++){
     const gx=x*4+px;
     const gy=y*4+py;
     const dst=(gy*outputWidth+gx)*4;
     const src=py*outSize+px;

     outputData.data[dst]=Math.max(0,Math.min(255,values[src]*255));
     outputData.data[dst+1]=Math.max(0,Math.min(255,values[plane+src]*255));
     outputData.data[dst+2]=Math.max(0,Math.min(255,values[plane*2+src]*255));
     outputData.data[dst+3]=255;
    }
   }

   completed++;
   status.textContent=`Memproses AI... ${Math.round(completed/total*100)}%`;

   await new Promise(resolve=>setTimeout(resolve,0));
  }
 }

 outputContext.putImageData(outputData,0,0);

 if(scale===4)return outputCanvas;

 const smaller=document.createElement("canvas");
 smaller.width=width*2;
 smaller.height=height*2;

 const context=smaller.getContext("2d");
 context.imageSmoothingEnabled=true;
 context.imageSmoothingQuality="high";
 context.drawImage(outputCanvas,0,0,smaller.width,smaller.height);

 return smaller;
}

enhance.addEventListener("click",async()=>{
 if(!selectedFile||busy)return;

 busy=true;
 enhance.disabled=true;
 download.style.display="none";

 try{
  await loadModel();

  const image=new Image();
  image.src=URL.createObjectURL(selectedFile);
  await image.decode();

  const result=await upscale(image);

  status.textContent="Menyimpan hasil...";

  const blob=await new Promise(resolve=>{
   result.toBlob(resolve,"image/png");
  });

  if(!blob)throw Error("Gagal membuat hasil foto.");

  const url=URL.createObjectURL(blob);
  download.href=url;
  download.download=`kael-hd-${scale}x.png`;
  download.style.display="block";

  status.textContent=`Berhasil! ${result.width} × ${result.height}`;

 }catch(error){
  console.error(error);
  status.textContent="Gagal: "+error.message;
 }finally{
  busy=false;
  enhance.disabled=!selectedFile;
 }
});
