const MODEL_URL="https://huggingface.co/Heliosoph/realesrgan-onnx/resolve/main/realesr-general-x4v3.onnx";
const MODEL_HASH="09b757accd747d7e423c1d352b3e8f23e77cc5742d04bae958d4eb8082b76fa4";

const TILE=128;
const OVERLAP=16;

const photo=document.querySelector("#photo");
const preview=document.querySelector("#preview");
const enhance=document.querySelector("#enhance");
const status=document.querySelector("#status");
const download=document.querySelector("#download");

let selectedFile=null;
let scale=2;
let session=null;
let busy=false;
let previewURL=null;
let downloadURL=null;

document.querySelectorAll(".opt").forEach(button=>{
 button.onclick=()=>{
  if(busy)return;
  document.querySelectorAll(".opt").forEach(x=>x.classList.remove("active"));
  button.classList.add("active");
  scale=Number(button.dataset.scale);
 };
});

photo.onchange=()=>{
 const file=photo.files[0];
 if(!file)return;

 if(!["image/jpeg","image/png","image/webp"].includes(file.type)){
  status.textContent="Format foto tidak didukung.";
  return;
 }

 if(previewURL)URL.revokeObjectURL(previewURL);
 previewURL=URL.createObjectURL(file);

 selectedFile=file;
 preview.src=previewURL;
 preview.style.display="block";
 download.style.display="none";
 enhance.disabled=false;

 status.textContent="Foto siap diproses.";
};

async function loadModel(){
 if(session)return session;

 status.textContent="Mengunduh model AI...";

 ort.env.wasm.numThreads=1;
 ort.env.wasm.wasmPaths=
 "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/";

 const response=await fetch(MODEL_URL);
 if(!response.ok)throw Error("Gagal mengunduh model.");

 const buffer=await response.arrayBuffer();

 const digest=await crypto.subtle.digest("SHA-256",buffer);
 const hash=[...new Uint8Array(digest)]
 .map(x=>x.toString(16).padStart(2,"0")).join("");

 if(hash!==MODEL_HASH)throw Error("Verifikasi model gagal.");

 session=await ort.InferenceSession.create(buffer,{
  executionProviders:["wasm"],
  graphOptimizationLevel:"all"
 });

 return session;
}

function positions(length){
 const result=[];
 const step=TILE-OVERLAP;

 for(let p=0;;p+=step){
  if(p+TILE>=length){
   result.push(Math.max(0,length-TILE));
   break;
  }
  result.push(p);
 }

 return [...new Set(result)];
}

async function upscale(image){
 const width=image.width;
 const height=image.height;

 const input=document.createElement("canvas");
 input.width=width;
 input.height=height;

 const ictx=input.getContext("2d",{willReadFrequently:true});
 ictx.drawImage(image,0,0);

 const outputWidth=width*4;
 const outputHeight=height*4;

 const output=document.createElement("canvas");
 output.width=outputWidth;
 output.height=outputHeight;

 const octx=output.getContext("2d",{willReadFrequently:true});

 const patch=document.createElement("canvas");
 patch.width=TILE;
 patch.height=TILE;

 const pctx=patch.getContext("2d",{willReadFrequently:true});

 const xs=positions(width);
 const ys=positions(height);
 const total=xs.length*ys.length;

 const inputName=session.inputNames[0];
 const outputName=session.outputNames[0];

 const n=TILE*TILE;
 const plane=TILE*TILE*16;

 let completed=0;

 for(let yi=0;yi<ys.length;yi++){
  for(let xi=0;xi<xs.length;xi++){

   const x=xs[xi];
   const y=ys[yi];

   const cropWidth=Math.min(TILE,width-x);
   const cropHeight=Math.min(TILE,height-y);

   pctx.clearRect(0,0,TILE,TILE);

   pctx.drawImage(
    input,
    x,y,cropWidth,cropHeight,
    0,0,cropWidth,cropHeight
   );

   const pixels=pctx.getImageData(
    0,0,TILE,TILE
   ).data;

   const tensor=new Float32Array(3*n);

   for(let i=0;i<n;i++){
    tensor[i]=pixels[i*4]/255;
    tensor[n+i]=pixels[i*4+1]/255;
    tensor[2*n+i]=pixels[i*4+2]/255;
   }

   const feeds={};
   feeds[inputName]=new ort.Tensor(
    "float32",tensor,[1,3,TILE,TILE]
   );

   const result=await session.run(feeds);
   const values=result[outputName].data;

   const tileCanvas=document.createElement("canvas");
   tileCanvas.width=cropWidth*4;
   tileCanvas.height=cropHeight*4;

   const tctx=tileCanvas.getContext("2d");
   const tileData=tctx.createImageData(
    cropWidth*4,cropHeight*4
   );

   const outSize=TILE*4;

   for(let py=0;py<cropHeight*4;py++){
    for(let px=0;px<cropWidth*4;px++){

     const src=py*outSize+px;
     const dst=(py*cropWidth*4+px)*4;

     tileData.data[dst]=Math.max(0,Math.min(255,values[src]*255));
     tileData.data[dst+1]=Math.max(0,Math.min(255,values[plane+src]*255));
     tileData.data[dst+2]=Math.max(0,Math.min(255,values[plane*2+src]*255));
     tileData.data[dst+3]=255;
    }
   }

   tctx.putImageData(tileData,0,0);

   const overlapX=xi===0?0:OVERLAP*4;
   const overlapY=yi===0?0:OVERLAP*4;

   octx.drawImage(
    tileCanvas,
    overlapX,overlapY,
    tileCanvas.width-overlapX,
    tileCanvas.height-overlapY,
    x*4+overlapX,
    y*4+overlapY,
    tileCanvas.width-overlapX,
    tileCanvas.height-overlapY
   );

   completed++;

   status.textContent=
   `AI memproses ${Math.round(completed/total*100)}%`;

   await new Promise(resolve=>setTimeout(resolve,0));
  }
 }

 if(scale===4)return output;

 const smaller=document.createElement("canvas");
 smaller.width=width*2;
 smaller.height=height*2;

 const sctx=smaller.getContext("2d");
 sctx.imageSmoothingEnabled=true;
 sctx.imageSmoothingQuality="high";
 sctx.drawImage(output,0,0,smaller.width,smaller.height);

 return smaller;
}

enhance.onclick=async()=>{
 if(!selectedFile||busy)return;

 busy=true;
 enhance.disabled=true;
 download.style.display="none";

 try{
  await loadModel();

  const image=new Image();
  const imageURL=URL.createObjectURL(selectedFile);

  image.src=imageURL;
  await image.decode();

  const result=await upscale(image);

  URL.revokeObjectURL(imageURL);

  status.textContent="Menyimpan foto...";

  const blob=await new Promise(resolve=>{
   result.toBlob(resolve,"image/png");
  });

  if(!blob)throw Error("Gagal membuat hasil foto.");

  if(downloadURL)URL.revokeObjectURL(downloadURL);
  downloadURL=URL.createObjectURL(blob);

  download.href=downloadURL;
  download.download=`kael-hd-${scale}x.png`;
  download.style.display="block";

  status.textContent=
  `Berhasil! ${result.width} × ${result.height}`;

 }catch(error){
  console.error(error);
  status.textContent="Gagal: "+error.message;
 }finally{
  busy=false;
  enhance.disabled=!selectedFile;
 }
};
